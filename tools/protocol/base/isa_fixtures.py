"""Raw ISA encoders and literal scalar checks, separate from both decoders."""

def iword(major, f3, imm=8, rd=3, rs1=4):
    return major | (rd<<7) | (f3<<12) | (rs1<<15) | ((imm&4095)<<20)

def rword(f3, upper=0, word=False, rd=3, rs1=4, rs2=5):
    return (0x3b if word else 0x33) | (rd<<7) | (f3<<12) | (rs1<<15) | (rs2<<20) | (upper<<25)

def sword(f3, imm=8, rs1=4, rs2=5):
    return 0x23 | ((imm&31)<<7) | (f3<<12) | (rs1<<15) | (rs2<<20) | (((imm>>5)&127)<<25)

def bword(f3, imm=8, rs1=4, rs2=5):
    return (0x63 | (((imm>>11)&1)<<7) | (((imm>>1)&15)<<8) | (f3<<12) |
            (rs1<<15) | (rs2<<20) | (((imm>>5)&63)<<25) | (((imm>>12)&1)<<31))

def jword(imm=8, rd=3):
    return (0x6f | (rd<<7) | (((imm>>12)&255)<<12) | (((imm>>11)&1)<<20) |
            (((imm>>1)&1023)<<21) | (((imm>>20)&1)<<31))

def templates():
    t={"LUI":0x12345000|0x37|(3<<7), "AUIPC":0x1000|0x17|(3<<7),
       "JAL":jword(), "JALR":iword(0x67,0)}
    for f3,name in ((0,"BEQ"),(1,"BNE"),(4,"BLT"),(5,"BGE"),(6,"BLTU"),(7,"BGEU")):
        t[name]=bword(f3)
    for f3,name in enumerate(("LB","LH","LW","LD","LBU","LHU","LWU")):
        t[name]=iword(0x03,f3)
    for f3,name in enumerate(("SB","SH","SW","SD")):
        t[name]=sword(f3)
    for f3,name in ((0,"ADDI"),(2,"SLTI"),(3,"SLTIU"),(4,"XORI"),(6,"ORI"),(7,"ANDI"),
                    (1,"SLLI"),(5,"SRLI")):
        t[name]=iword(0x13,f3)
    t["SRAI"]=iword(0x13,5,0x408)
    for name,f3,upper in (("ADD",0,0),("SUB",0,32),("SLL",1,0),("SLT",2,0),("SLTU",3,0),
                          ("XOR",4,0),("SRL",5,0),("SRA",5,32),("OR",6,0),("AND",7,0)):
        t[name]=rword(f3,upper)
    t.update(ADDIW=iword(0x1b,0),SLLIW=iword(0x1b,1),SRLIW=iword(0x1b,5),SRAIW=iword(0x1b,5,0x408),
             ADDW=rword(0,word=True),SUBW=rword(0,32,word=True),SLLW=rword(1,word=True),
             SRLW=rword(5,word=True),SRAW=rword(5,32,word=True),FENCE=0x0f,ECALL=0x73,EBREAK=0x100073)
    return t

# a=40,b=2,PC=64,imm=8 except upper immediates above. Loads/stores use
# a=4088, giving EA=4096 and old RAM word0x8877665544332211.
LITERAL_RESULTS={"LUI":0x12345000,"AUIPC":4160,"JAL":68,"JALR":68,
    "LB":0x11,"LH":0x2211,"LW":0x44332211,"LD":0x8877665544332211,
    "LBU":0x11,"LHU":0x2211,"LWU":0x44332211,
    "ADDI":48,"SLTI":0,"SLTIU":0,"XORI":32,"ORI":40,"ANDI":8,
    "SLLI":10240,"SRLI":0,"SRAI":0,"ADD":42,"SUB":38,"SLL":160,"SLT":0,"SLTU":0,
    "XOR":42,"SRL":10,"SRA":10,"OR":42,"AND":0,"ADDIW":48,"SLLIW":10240,"SRLIW":0,
    "SRAIW":0,"ADDW":42,"SUBW":38,"SLLW":160,"SRLW":10,"SRAW":10}
