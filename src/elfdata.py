"""
DATA PROCESSING (handbook Sec. 2.3.3): ELF parsing, ground-truth labels, disassembly.

* `load_binary`  - .text bytes + function-start labels from the ELF symbol table.
* `disassemble`  - linear-sweep disassembly (capstone, x86-64) with each
                   instruction normalized into PalmTree's token format.
* `strip_copy`   - produces a stripped copy of a binary (what an analyst gets).
"""
import re
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np
from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from elftools.elf.elffile import ELFFile

# C-runtime start-up stubs that the linker copies verbatim into every binary.
# They are byte-identical across all programs, so we exclude them from training
# and scoring (otherwise a model gets free credit for memorizing them).
CRT_FUNCS = {"_start", "deregister_tm_clones", "register_tm_clones",
             "__do_global_dtors_aux", "frame_dummy", "_dl_relocate_static_pie",
             "_init", "_fini", "__libc_csu_init", "__libc_csu_fini"}


@dataclass
class Binary:
    name: str
    text: np.ndarray                 # uint8 bytes of .text
    vaddr: int                       # virtual address of .text
    starts: np.ndarray               # byte offsets (into .text) of function starts
    mask: np.ndarray                 # bool per byte: True = scored / trained on
    func_names: dict = field(default_factory=dict)   # offset -> symbol name
    func_sizes: dict = field(default_factory=dict)   # offset -> size

    @property
    def labels(self):
        y = np.zeros(len(self.text), dtype=np.int64)
        y[self.starts] = 1
        return y


def load_binary(path, name=None, use_symbols=True):
    """Read .text and (if present) ground-truth function starts from .symtab."""
    with open(path, "rb") as f:
        elf = ELFFile(f)
        text = elf.get_section_by_name(".text")
        data = np.frombuffer(text.data(), dtype=np.uint8).copy()
        vaddr, size = text["sh_addr"], text["sh_size"]
        starts, names, sizes = [], {}, {}
        mask = np.ones(size, dtype=bool)
        symtab = elf.get_section_by_name(".symtab") if use_symbols else None
        if symtab is not None:
            seen = set()
            for s in symtab.iter_symbols():
                if s["st_info"]["type"] != "STT_FUNC":
                    continue
                a, sz = s["st_value"], s["st_size"]
                if not (vaddr <= a < vaddr + size) or a in seen:
                    continue
                off = a - vaddr
                if s.name in CRT_FUNCS:
                    mask[off: off + max(sz, 1)] = False
                    continue
                if sz == 0:
                    continue
                seen.add(a)
                starts.append(off)
                names[off] = s.name
                sizes[off] = sz
            # also ignore the alignment padding that follows a CRT stub
            # (up to the next real function) so the masked region is contiguous
    return Binary(name or str(path), data, vaddr, np.array(sorted(starts), dtype=np.int64),
                  mask, names, sizes)


# ---------------------------------------------------------------- disassembly
_md = Cs(CS_ARCH_X86, CS_MODE_64)
_md.skipdata = True                      # keep going over undecodable bytes
_BRANCH = re.compile(r"^(j\w+|call|loop\w*|jrcxz|jecxz)$")
_NUM = re.compile(r"^-?\d+$")


def normalize(mnemonic, op_str):
    """Capstone Intel syntax -> PalmTree (Binary Ninja-style) token string.
    e.g. 'mov', 'qword ptr [rbp - 8], rax' -> 'mov qword [ rbp - 0x8 ] rax'"""
    if _BRANCH.match(mnemonic) and op_str.startswith("0x"):
        return f"{mnemonic} address"
    s = op_str.replace(" ptr", "").replace(",", " ")
    s = re.sub(r"\[rip [+-] 0x[0-9a-f]+\]", "[ rel address ]", s)
    s = s.replace("[", " [ ").replace("]", " ] ").replace("+", " + ").replace("*", " * ").replace(":", " : ")
    toks = []
    for t in s.split():
        if _NUM.match(t):
            v = int(t)
            t = hex(v) if v >= 0 else "-" + hex(-v)
        elif t.startswith("0x") and len(t) > 6:
            t = "address"            # same rule as the handbook's parse_instruction()
        toks.append(t)
    return " ".join([mnemonic] + toks)


@dataclass
class Disasm:
    offsets: np.ndarray      # byte offset of each instruction inside .text
    sizes: np.ndarray
    text: list               # normalized instruction strings (PalmTree format)
    raw: list                # human-readable 'mnemonic op_str'


def disassemble(b: Binary) -> Disasm:
    offs, sizes, norm, raw = [], [], [], []
    for (addr, size, mn, op) in _md.disasm_lite(b.text.tobytes(), b.vaddr):
        offs.append(addr - b.vaddr)
        sizes.append(size)
        norm.append(normalize(mn, op))
        raw.append(f"{mn} {op}".strip())
    return Disasm(np.array(offs), np.array(sizes), norm, raw)


def strip_copy(src, dst):
    shutil.copy(src, dst)
    subprocess.run(["strip", "-s", str(dst)], check=True)
    return dst
