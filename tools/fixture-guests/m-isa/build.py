"""Builds the m-isa guests (tests/fixtures/m-isa, and the ROMs of tests/fixtures/guests-phase-a): one compiled
workload object per (workload, ISA), linked twice.

For every workload and ISA (rv64im, rv64i):
  1. clang -cc1 (RISC-V bitcode, optimisation at LTO) -> workload.bc;
  2. rust-lld -r (LTO codegen, no constant pools) -> workload.o, the compiled workload object;
  3. link workload.o with each system's start/IO shim (and, for rv64i, the compiler-rt routines
     that emulate multiplication and division):
       Magnetar: selected/{start.c,link.ld}, raw image at 0 -> .rom;
       Jolt: shims/{jolt-start.c,jolt.ld}, ELF at 0x80000000 -> .elf.
Both links use --no-relax and keep the workload's code bytes; the record lists every command and
the SHA-256 of every source, intermediate and artifact. Also builds a host-native oracle per
workload (`native/<workload> N SEED` prints the output).

usage: python3 build.py OUT_DIR    (OUT_DIR must not exist)
Environment: CLANG (default `clang`; the committed files were built with clang 21.1.8 from LLVM's Linux x86-64 release,
which m-isa/fetch_llvm.sh fetches),
CRT_BUILTINS (compiler-rt's lib/builtins at llvmorg-21.1.8; fetch_crt.sh fetches the files used), RUSTUP_HOME as
rustup uses it: rust-lld and llvm-objcopy/readobj/nm come from Rust 1.95 with its llvm-tools component.
"""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE
SELECTED = HERE / 'selected'
FROZEN = HERE / 'frozen'
CRT = pathlib.Path(os.environ['CRT_BUILTINS']).resolve()
CLANG = os.environ.get('CLANG', 'clang')
TOOLCHAIN = '1.95'

# name -> (source, extra cc1 flags)
WORKLOADS = {
    'arithmetic': (SELECTED / 'arithmetic.c', []),
    'branches': (SELECTED / 'branches.c', []),
    'memory': (SELECTED / 'memory.c', []),
    'ram-shifts': (FROZEN / 'selected.c', ['-DWORKLOAD_SHA256=0', '-I', str(FROZEN)]),
    'software-sha256': (FROZEN / 'selected.c', ['-DWORKLOAD_SHA256=1', '-I', str(FROZEN)]),
    'bignum-mul': (HERE / 'guests/bignum-mul.c', []),
    'divrem': (HERE / 'guests/divrem.c', []),
}
ISAS = ('rv64im', 'rv64i')
# compiler-rt builtins a riscv64 build without M uses for the libcalls clang emits
# (generic sources plus riscv/muldi3.S, as compiler-rt's CMake selects for riscv64).
CRT_C = ['multi3.c', 'udivdi3.c', 'umoddi3.c']
# divdi3.c/moddi3.c reach the unsigned quotient through __udivmoddi4, whose __builtin_ctz lowers
# (no Zbb) to a de Bruijn table in .rodata, which a Harvard code image cannot hold. The signed
# routines are therefore compiler-rt's own __divXi3/__modXi3 (int_div_impl.inc) over __udivdi3 /
# __umoddi3, the table-free clz shift-subtract of int_div_impl.inc.
CRT_SIGNED = {
    'divdi3': ('#define COMPUTE_UDIV(a, b) __udivdi3((a), (b))',
               'COMPILER_RT_ABI di_int __divdi3(di_int a, di_int b) { return __divXi3(a, b); }'),
    'moddi3': ('#define ASSIGN_UMOD(res, a, b) ((res) = __umoddi3((a), (b)))',
               'COMPILER_RT_ABI di_int __moddi3(di_int a, di_int b) { return __modXi3(a, b); }'),
}
LTO_FLAGS = ['--lto-O2', '-mllvm=-riscv-disable-using-constant-pool-for-large-ints']
ROM_BYTES = 1 << 16


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def cc1(isa):
    m = '+m' if isa == 'rv64im' else '-m'
    return ['-cc1', '-triple', 'riscv64-unknown-unknown-elf', '-target-cpu', 'generic-rv64', '-target-abi', 'lp64',
            '-target-feature', '+i', '-target-feature', m, '-target-feature', '-a', '-target-feature', '-c',
            '-target-feature', '-f', '-target-feature', '-d', '-target-feature', '-relax', '-O2', '-ffreestanding',
            '-emit-llvm-bc']


def main():
    out = pathlib.Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = dict(status='running', commands=[], sources={}, tools={}, workloads={}, crt={})

    def save():
        (out / 'build-record.json').write_text(json.dumps(record, indent=2) + '\n')

    def run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        r = subprocess.run(cmd, capture_output=True, text=True, **kw)
        record['commands'].append(dict(command=cmd, exit_code=r.returncode, stderr=r.stderr[-2000:]))
        if r.returncode:
            save()
            raise RuntimeError(f'{cmd}\n{r.stderr}')
        return r.stdout

    env = dict(os.environ, RUSTUP_TOOLCHAIN=TOOLCHAIN)
    sysroot = pathlib.Path(run(['rustc', '--print', 'sysroot'], env=env).strip())
    host = next(x.split(': ', 1)[1] for x in run(['rustc', '-vV'], env=env).splitlines() if x.startswith('host: '))
    lld = sysroot / 'lib/rustlib' / host / 'bin/rust-lld'
    record['tools'] = dict(clang=run([CLANG, '--version']).splitlines()[0], clang_path=run(['which', CLANG]).strip(),
                           rust_lld=run([lld, '-flavor', 'gnu', '--version']).strip(), rust_lld_path=str(lld),
                           rust_lld_sha256=sha(lld), rustc=run(['rustc', '--version'], env=env).strip())
    shims = {'magnetar-start.c': SELECTED / 'start.c', 'magnetar.ld': SELECTED / 'link.ld',
             'jolt-start.c': HERE / 'shims/jolt-start.c', 'jolt.ld': HERE / 'shims/jolt.ld'}
    for p in [*{s for s, _ in WORKLOADS.values()}, FROZEN / 'ram-shifts.h', FROZEN / 'software-sha256.h', *shims.values(),
              HERE / 'build.py', HERE / 'native.c']:
        record['sources'][str(p.relative_to(ROOT))] = sha(p)
    for f in CRT_C + ['divdi3.c', 'moddi3.c', 'riscv/muldi3.S', 'riscv/int_mul_impl.inc', 'int_div_impl.inc', 'int_lib.h', 'int_types.h',
                      'int_util.h', 'int_endianness.h', 'assembly.h']:
        record['crt'][f] = sha(CRT / f)
    record['crt_origin'] = 'llvm-project llvmorg-21.1.8 compiler-rt/lib/builtins (Apache-2.0 WITH LLVM-exception)'

    def lto(inputs, obj):
        """Relocatable LTO: bitcode in, one RISC-V ELF relocatable object out."""
        run([lld, '-flavor', 'gnu', '-r', *LTO_FLAGS, *inputs, '-o', obj])
        return obj

    for isa in ISAS:
        d = out / isa
        d.mkdir()
        # Shims, compiled for the same ISA.
        run([CLANG, *cc1(isa), '-o', d / 'magnetar-start.bc', shims['magnetar-start.c']])
        run([CLANG, *cc1(isa), '-o', d / 'jolt-start.bc', shims['jolt-start.c']])
        mstart = lto([d / 'magnetar-start.bc'], d / 'magnetar-start.o')
        jstart = lto([d / 'jolt-start.bc'], d / 'jolt-start.o')
        crt = []
        if isa == 'rv64i':
            # riscv/muldi3.S (xlen 64) assembled by the LTO backend from module-level asm.
            asm = run([CLANG, '-cc1', '-E', '-triple', 'riscv64-unknown-unknown-elf', '-x', 'assembler-with-cpp',
                       '-I', CRT, CRT / 'riscv/muldi3.S'])
            asm = '\n'.join(l for l in asm.splitlines() if l.strip() and not l.startswith('#'))
            asm = asm.replace('.text', '.section .text.__muldi3,"ax",@progbits', 1)
            (d / 'crt-muldi3.c').write_text('/* riscv/muldi3.S (compiler-rt llvmorg-21.1.8), preprocessed for xlen 64 */\n'
                                            '__asm__(' + json.dumps(asm + '\n') + ');\n')
            bcs = [d / 'crt-muldi3.bc']
            run([CLANG, *cc1(isa), '-o', bcs[0], d / 'crt-muldi3.c'])
            srcs = [CRT / f for f in CRT_C]
            for name, (define, body) in CRT_SIGNED.items():
                src = d / f'crt-{name}.c'
                src.write_text(f'/* compiler-rt {name}.c with a table-free unsigned step (build.py) */\n'
                               '#include "int_lib.h"\n#define fixint_t di_int\n#define fixuint_t du_int\n'
                               'COMPILER_RT_ABI du_int __udivdi3(du_int a, du_int b);\n'
                               'COMPILER_RT_ABI du_int __umoddi3(du_int a, du_int b);\n'
                               f'{define}\n#include "int_div_impl.inc"\n{body}\n')
                srcs.append(src)
            for src in srcs:
                bc = d / ('crt-' + src.name.removeprefix('crt-').replace('.c', '.bc'))
                run([CLANG, *cc1(isa), '-fno-builtin', '-I', CRT, '-o', bc, src])
                bcs.append(bc)
            crt = [lto(bcs, d / 'crt.o')]
            sections = run([objtool('llvm-readobj'), '-S', crt[0]])
            if re.search(r'Name: \.(s?rodata|s?data|s?bss)', sections):
                raise RuntimeError('compiler-rt object holds data')
            record['crt'][f'{isa}/crt.o'] = sha(crt[0])
        for name, (src, extra) in WORKLOADS.items():
            bc = d / f'{name}.bc'
            run([CLANG, *cc1(isa), *extra, '-o', bc, src])
            obj = lto([bc], d / f'{name}.o')
            relocs = run([objtool('llvm-readobj'), '-r', obj])
            kinds = sorted(set(re.findall(r'R_RISCV_\w+', relocs)))
            sections = run([objtool('llvm-readobj'), '-S', obj])
            alloc_data = [s for s in re.findall(r'Name: (\S+)', sections) if re.match(r'\.(s?rodata|s?data|s?bss)', s)]
            if alloc_data or set(kinds) - {'R_RISCV_CALL', 'R_RISCV_CALL_PLT', 'R_RISCV_BRANCH', 'R_RISCV_JAL'}:
                raise RuntimeError((name, isa, 'workload object must be position-independent code only', kinds, alloc_data))
            rom = d / f'{name}.rom'
            run([lld, '-flavor', 'gnu', '--no-relax', '--gc-sections', '-T', shims['magnetar.ld'], '--oformat=binary',
                 mstart, obj, *crt, '-o', rom])
            raw = rom.read_bytes()
            if not raw or len(raw) % 4 or len(raw) > ROM_BYTES:
                raise RuntimeError((name, isa, 'ROM size', len(raw)))
            rom.write_bytes(raw + bytes(ROM_BYTES - len(raw)))
            elf = d / f'{name}.elf'
            run([lld, '-flavor', 'gnu', '--no-relax', '--gc-sections', '-T', shims['jolt.ld'], jstart, obj, *crt, '-o', elf])
            text = d / f'{name}.elf.text'
            run([objtool('llvm-objcopy'), '-O', 'binary', '--only-section=.text', elf, text])
            # The workload's code bytes: guest_main's size from the object, located in both images.
            syms = run([objtool('llvm-nm'), '-S', '--defined-only', obj])
            record['workloads'].setdefault(name, {})[isa] = dict(
                source=str(src.relative_to(ROOT)), cc1_extra=extra, bitcode_sha256=sha(bc), object_sha256=sha(obj),
                object_relocations=kinds, object_symbols=syms.split('\n')[:40], rom=str(rom), rom_sha256=sha(rom),
                rom_text_bytes=len(raw), elf=str(elf), elf_sha256=sha(elf), elf_text_bytes=text.stat().st_size,
                compiler_rt=[str(c) for c in crt])
            save()
    # Host-native oracles (independent of the RISC-V compilation).
    nat = out / 'native'
    nat.mkdir()
    for name, (src, extra) in WORKLOADS.items():
        defs = [e for e in extra if e.startswith('-D')]
        incs = [str(FROZEN)] if '-I' in extra else []
        run([CLANG, '-O1', *defs, *[f'-I{i}' for i in incs], '-o', nat / name, HERE / 'native.c', src])
    record['status'] = 'PASS'
    save()
    print(json.dumps({k: {i: v['rom_sha256'][:16] + ' ' + v['elf_sha256'][:16] for i, v in w.items()}
                      for k, w in record['workloads'].items()}, indent=1))


def objtool(name):
    """LLVM binary utilities (inspection and objcopy only) from Rust's llvm-tools component."""
    env = dict(os.environ, RUSTUP_TOOLCHAIN=TOOLCHAIN)
    sysroot = subprocess.run(['rustc', '--print', 'sysroot'], env=env, capture_output=True, text=True, check=True).stdout
    host = next(x.split(': ', 1)[1] for x in subprocess.run(['rustc', '-vV'], env=env, capture_output=True, text=True,
                                                             check=True).stdout.splitlines() if x.startswith('host: '))
    return pathlib.Path(sysroot.strip()) / 'lib/rustlib' / host / 'bin' / name


if __name__ == '__main__':
    main()
