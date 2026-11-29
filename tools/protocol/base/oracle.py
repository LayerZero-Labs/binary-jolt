"""Independent integer RV64I/Harvard EEI oracle.

This module imports neither the candidate decoder, matrix compiler nor microcode.
Instructions are decoded directly from standard bit fields.
It is an architectural oracle, not a proof provider or runtime admission API.
"""
from dataclasses import dataclass

MASK = (1 << 64) - 1

def sext(value, width):
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) else value

def decode(raw):
    if type(raw) is not int or not 0 <= raw < 1 << 32:
        raise ValueError("canonical instruction u32 required")
    major, function, upper = raw & 127, (raw >> 12) & 7, raw >> 25
    op = None
    if major in (0x37,0x17,0x6f):
        op = {0x37:"LUI",0x17:"AUIPC",0x6f:"JAL"}[major]
    elif major == 0x67 and function == 0:
        op = "JALR"
    elif major == 0x63:
        op = {0:"BEQ",1:"BNE",4:"BLT",5:"BGE",6:"BLTU",7:"BGEU"}.get(function)
    elif major == 0x03:
        op = {0:"LB",1:"LH",2:"LW",3:"LD",4:"LBU",5:"LHU",6:"LWU"}.get(function)
    elif major == 0x23:
        op = {0:"SB",1:"SH",2:"SW",3:"SD"}.get(function)
    elif major == 0x13:
        op = {0:"ADDI",2:"SLTI",3:"SLTIU",4:"XORI",6:"ORI",7:"ANDI"}.get(function)
        if function == 1 and raw >> 26 == 0:
            op = "SLLI"
        if function == 5 and raw >> 26 in (0,16):
            op = "SRLI" if raw >> 26 == 0 else "SRAI"
    elif major == 0x33:
        if upper == 0:
            op = {0:"ADD",1:"SLL",2:"SLT",3:"SLTU",4:"XOR",5:"SRL",6:"OR",7:"AND"}.get(function)
        elif upper == 32:
            op = {0:"SUB",5:"SRA"}.get(function)
    elif major == 0x1b:
        if function == 0:
            op = "ADDIW"
        elif function == 1 and upper == 0:
            op = "SLLIW"
        elif function == 5 and upper in (0,32):
            op = "SRLIW" if upper == 0 else "SRAIW"
    elif major == 0x3b:
        if upper == 0:
            op = {0:"ADDW",1:"SLLW",5:"SRLW"}.get(function)
        elif upper == 32:
            op = {0:"SUBW",5:"SRAW"}.get(function)
    elif major == 0x0f and function == 0:
        op = "FENCE"
    elif raw in (0x00000073,0x00100073):
        op = "ECALL" if raw == 0x73 else "EBREAK"
    # Immediate extraction is intentionally separate from legality. Unused raw
    # rs/rd/immediate fields remain present even on FENCE and invalid words.
    if major in (0x37,0x17):
        immediate = sext(raw & 0xfffff000,32)
    elif major == 0x6f:
        immediate = sext(((raw >> 31) << 20) | (((raw >> 12) & 255) << 12) |
                         (((raw >> 20) & 1) << 11) | (((raw >> 21) & 1023) << 1),21)
    elif major == 0x63:
        immediate = sext(((raw >> 31) << 12) | (((raw >> 7) & 1) << 11) |
                         (((raw >> 25) & 63) << 5) | (((raw >> 8) & 15) << 1),13)
    elif major == 0x23:
        immediate = sext(((raw >> 25) << 5) | ((raw >> 7) & 31),12)
    elif major in (0x33,0x3b):
        immediate = 0
    else:
        immediate = sext(raw >> 20,12)
    return dict(op=op, rd=(raw >> 7) & 31, rs1=(raw >> 15) & 31,
                rs2=(raw >> 20) & 31, imm=immediate & MASK, shamt=(raw >> 20) & 63)

@dataclass(frozen=True)
class State:
    pc: int
    registers: tuple
    halted: bool = False
    cause: int = 0

    def __post_init__(self):
        if type(self.pc) is not int or not 0 <= self.pc <= MASK:
            raise ValueError("PC must be u64")
        if len(self.registers) != 32 or self.registers[0] != 0 or any(
                type(x) is not int or not 0 <= x <= MASK for x in self.registers):
            raise ValueError("exactly32 architectural registers with x0=0 required")
        if type(self.halted) is not bool or type(self.cause) is not int or not 0 <= self.cause <= 15:
            raise ValueError("canonical status required")
        if not self.halted and self.cause:
            raise ValueError("running has no cause")

def initial(public_input=bytes(128), private_input=bytes(128), public_memory=()):
    if len(public_input) != 128 or len(private_input) != 128 or len(public_memory) > 1024:
        raise ValueError("selected EEI input/initial-memory bounds")
    memory = {}
    previous = -1
    for address,value in public_memory:
        if (type(address) is not int or type(value) is not int or not 0 <= address <= MASK or
            address & 7 or address <= previous or not 0 < value <= MASK or 4096 <= address < 4352):
            raise ValueError("canonical sparse public memory or input-window collision")
        previous = address
        memory[address >> 3] = value
    for base,data in ((4096,public_input),(4224,private_input)):
        for index in range(16):
            value = int.from_bytes(data[8*index:8*index+8],"little")
            if value:
                memory[(base >> 3) + index] = value
    registers = [0] * 32
    registers[2],registers[10] = 8192,4096
    return State(0,tuple(registers)),memory

def validate_rom(rom):
    if len(rom) != 65536:
        raise ValueError("fixed EEI ROM bounds")
    words = [int.from_bytes(rom[i:i+4],"little") for i in range(0,len(rom),4)]
    padding = False
    for word in words:
        padding |= word == 0
        if word and (padding or decode(word)["op"] is None):
            raise ValueError("invalid instruction or nonzero word after zero suffix")
    if not words[0]:
        raise ValueError("empty program")
    return words + [0] * (16384-len(words))

def step(raw, state, memory, rom_bytes=65536):
    d = decode(raw)
    name, immediate = d["op"],d["imm"]
    active = not state.halted and state.pc % 4 == 0 and state.pc < rom_bytes
    legal = active and name is not None
    read1 = 10 if state.halted or legal and name == "EBREAK" else d["rs1"] if legal else 0
    read2 = d["rs2"] if legal else 0
    a,b = state.registers[read1],state.registers[read2]
    address = (a + immediate) & MASK
    target = ((address & ~1) if name == "JALR" else (state.pc + immediate) & MASK)
    predicates = {"BEQ":a==b,"BNE":a!=b,"BLT":sext(a,64)<sext(b,64),
                  "BGE":sext(a,64)>=sext(b,64),"BLTU":a<b,"BGEU":a>=b}
    control = name in ("JAL","JALR") or predicates.get(name,False)
    widths = {"LB":1,"LBU":1,"LH":2,"LHU":2,"LW":4,"LWU":4,"LD":8,
              "SB":1,"SH":2,"SW":4,"SD":8}
    fault = None
    if not state.halted:
        if state.pc & 3:
            fault = 0
        elif state.pc >= rom_bytes:
            fault = 1
        elif name is None:
            fault = 2
        elif name == "EBREAK":
            fault = 3
        elif name == "ECALL":
            fault = 8
        elif name in widths and address % widths[name]:
            fault = 4 if name[0] == "L" else 6
        elif control and target & 3:
            fault = 0
    normal = not state.halted and fault is None
    next_pc = state.pc if state.halted or fault is not None else target if control else (state.pc + 4) & MASK
    word_address = address >> 3 if normal and name in widths else 0
    old = memory.get(word_address,0)
    value = 0
    if name == "LUI":
        value = immediate
    elif name == "AUIPC":
        value = (state.pc + immediate) & MASK
    elif name in ("JAL","JALR"):
        value = (state.pc + 4) & MASK
    elif name in ("LB","LH","LW","LD","LBU","LHU","LWU"):
        bits = widths[name] * 8
        value = (old >> ((address & 7) * 8)) & ((1 << bits) - 1)
        if name in ("LB","LH","LW"):
            value = sext(value,bits) & MASK
    elif name in ("ADD","ADDW","ADDI","ADDIW"):
        value = (a + (immediate if name in ("ADDI","ADDIW") else b)) & MASK
    elif name in ("SUB","SUBW"):
        value = (a - b) & MASK
    elif name in ("SLT","SLTI"):
        value = int(sext(a,64) < sext(immediate if name == "SLTI" else b,64))
    elif name in ("SLTU","SLTIU"):
        value = int(a < (immediate if name == "SLTIU" else b))
    elif name in ("XOR","XORI"):
        value = a ^ (immediate if name == "XORI" else b)
    elif name in ("OR","ORI"):
        value = a | (immediate if name == "ORI" else b)
    elif name in ("AND","ANDI"):
        value = a & (immediate if name == "ANDI" else b)
    elif name and name.startswith(("SLL","SRL","SRA")):
        bits = 32 if name.endswith("W") else 64
        amount = (d["shamt"] if "I" in name else b) % bits
        source = a & ((1 << bits) - 1)
        if name.startswith("SLL"):
            value = (source << amount) & ((1 << bits) - 1)
        elif name.startswith("SRL"):
            value = source >> amount
        else:
            value = sext(source,bits) >> amount
        if bits == 32:
            value = sext(value,32)
        value &= MASK
    if name in ("ADDW","SUBW","ADDIW"):
        value = sext(value,32) & MASK
    writing = normal and d["rd"] != 0 and name not in (*predicates,"SB","SH","SW","SD","FENCE","ECALL","EBREAK")
    register_address = d["rd"] if writing else 0
    registers = list(state.registers)
    registers[register_address] = value if writing else 0
    new = old
    storing = normal and name in ("SB","SH","SW","SD")
    after_memory = memory
    if storing:
        mask = ((1 << (widths[name]*8)) - 1) << ((address & 7)*8)
        new = (old & ~mask) | ((b << ((address & 7)*8)) & mask)
        after_memory = dict(memory)
        if new:
            after_memory[word_address] = new
        else:
            after_memory.pop(word_address,None)
    after = State(next_pc,tuple(registers),state.halted or fault is not None,
                  state.cause if state.halted else fault if fault is not None else 0)
    return after,after_memory,dict(operation=name,decoded=d,read_addresses=[read1,read2],
        read_values=[a,b],write_address=register_address,write_value=value if writing else 0,
        memory_address=word_address,memory_old=old,memory_new=new,memory_increment=old^new,
        store=storing,byte_offset=address & 7,fetch_address=state.pc >> 2 if active else 0,
        fault=fault,architectural_effect_committed=normal)

def run_rom(rom,public_input=bytes(128),private_input=bytes(128),public_memory=(),max_steps=32768):
    """Bounded independent whole architectural execution, without microcode.

    Returned boundaries are engineering oracle data, not a VM proof. A capacity
    failure is retained; neither faults nor missing EBREAK are successful runs.
    """
    words=validate_rom(rom)
    current,memory=initial(public_input,private_input,public_memory)
    boundaries=[]
    for index in range(max_steps):
        fetch=current.pc//4 if current.pc%4==0 and current.pc<65536 else 0
        raw=words[fetch]
        after,next_memory,observed=step(raw,current,memory)
        boundaries.append(dict(raw=raw,before=current,after=after,observation=observed))
        current,memory=after,next_memory
        if current.halted:
            if current.cause!=3:raise ValueError(("unsuccessful architectural halt",current.cause,index,current.pc))
            return dict(state=current,memory=memory,boundaries=boundaries,architectural_cycles=index+1,
                        output_u64=current.registers[10],production_admission=False)
    raise ValueError("architectural capacity exhausted before EBREAK")
