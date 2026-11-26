"""Compile the LIF core for several RISC-V variants, measure code size and
instruction counts, and check results bit-for-bit against a Python reference.

Instruction counts are from an instruction-level emulator (Unicorn) or, where the
emulator lacks an extension, from the disassembly. They are not cycle counts and
not silicon measurements.
"""
import json
import math
import re
import struct
import subprocess
import sys

import numpy as np
from unicorn import Uc, UC_ARCH_RISCV, UC_MODE_RISCV32, UC_HOOK_CODE, UcError
from unicorn import riscv_const as R

CODE = 0x10000
DATA = 0x80000
SENT = CODE + 0xF000

VARIANTS = [
    # key, march, mabi, defines, emulate, example chips
    ("rv32ec", "rv32ec", "ilp32e", ["-DNO_MUL"], True, "WCH CH32V003"),
    ("rv32ec_zmmul", "rv32ec_zmmul", "ilp32e", [], True, "WCH CH32V002/004/006"),
    ("rv32imc", "rv32imc", "ilp32", [], True, "ESP32-C3"),
    ("rv32imac", "rv32imac", "ilp32", [], True, "ESP32-C6 (both cores), ESP32-H2"),
    ("rv32imac_b_zc", "rv32imac_zba_zbb_zbs_zbkb_zcb_zcmp", "ilp32", [], False, "RP2350 Hazard3"),
    ("rv32imafc", "rv32imafc", "ilp32f", ["-DHAVE_F"], True, "ESP32-P4 HP cores, CH32V30x"),
    ("rv32imac_zicond_zbb", "rv32imac_zicond_zbb", "ilp32", [], False, "cores with Zicond and Zbb"),
]


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr)
    return r.stdout


def build(key, march, mabi, defs, extra=()):
    obj, elf, binf = f"{key}.o", f"{key}.elf", f"{key}.bin"
    base = ["clang", "--target=riscv32-unknown-elf", f"-march={march}", f"-mabi={mabi}", "-O2",
            "-ffreestanding", "-fno-builtin", "-nostdlib", "-mno-relax", *defs, *extra]
    sh(base + ["-c", "lif_core.c", "-o", obj])
    sh(base + ["-S", "lif_core.c", "-o", f"{key}.s"])
    sh(["ld.lld", "-Ttext=0x10000", "--entry=lif_step_shift", obj, "-o", elf])
    sh(["llvm-objcopy", "-O", "binary", "--only-section=.text", elf, binf])
    syms = {}
    for line in sh(["llvm-nm", "-S", "--defined-only", elf]).splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "Tt":
            syms[p[3]] = (int(p[0], 16), int(p[1], 16))
    dis = sh(["llvm-objdump", "-d", "--no-show-raw-insn", elf])
    static = {}
    cur = None
    for line in dis.splitlines():
        m = re.match(r"^[0-9a-f]+ <(\w+)>:", line)
        if m:
            cur = m.group(1)
            static[cur] = []
            continue
        m = re.match(r"^\s*[0-9a-f]+:\s+(\S+)(.*)$", line)
        if m and cur:
            static[cur].append((m.group(1) + " " + m.group(2).strip()).strip())
    return syms, static, open(binf, "rb").read()


class Emu:
    def __init__(self, text):
        self.mu = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
        self.mu.mem_map(CODE, 0x10000)
        self.mu.mem_map(DATA, 0x20000)
        self.mu.mem_write(CODE, text)
        self.n = 0
        self.mu.hook_add(UC_HOOK_CODE, self._hook)
        try:  # enable the FPU where the emulator exposes mstatus
            self.mu.reg_write(R.UC_RISCV_REG_MSTATUS, self.mu.reg_read(R.UC_RISCV_REG_MSTATUS) | 0x6000)
        except Exception:
            pass

    def _hook(self, mu, addr, size, user):
        self.n += 1

    def call(self, addr, args, fargs=(), nreg=7):
        regs = [R.UC_RISCV_REG_A0, R.UC_RISCV_REG_A1, R.UC_RISCV_REG_A2, R.UC_RISCV_REG_A3,
                R.UC_RISCV_REG_A4, R.UC_RISCV_REG_A5, R.UC_RISCV_REG_A6]
        for r, v in zip(regs[:nreg], args[:nreg]):
            self.mu.reg_write(r, v & 0xFFFFFFFF)
        sp = DATA + 0x1F000
        if len(args) > nreg:
            self.mu.mem_write(sp, struct.pack("<%dI" % (len(args) - nreg), *[a & 0xFFFFFFFF for a in args[nreg:]]))
        fregs = [R.UC_RISCV_REG_FA0, R.UC_RISCV_REG_FA1]
        for r, v in zip(fregs, fargs):
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            self.mu.reg_write(r, 0xFFFFFFFF00000000 | bits)
        self.mu.reg_write(R.UC_RISCV_REG_SP, sp)
        self.mu.reg_write(R.UC_RISCV_REG_RA, SENT)
        self.n = 0
        self.mu.emu_start(addr, SENT)
        a0 = self.mu.reg_read(R.UC_RISCV_REG_A0) & 0xFFFFFFFF
        return a0, self.n

    def w32(self, addr, vals):
        self.mu.mem_write(addr, struct.pack("<%di" % len(vals), *vals))

    def r32(self, addr, n):
        return list(struct.unpack("<%di" % n, bytes(self.mu.mem_read(addr, 4 * n))))


rng = np.random.default_rng(7)
ONE = 1 << 15
NS = 10000
xs = [int(v) for v in np.round(rng.normal(0.55, 0.6, NS) * ONE)]
BETA, THETA, URESET, K = 31170, 15 * ONE, -5 * ONE, 5
cx = rng.normal(0.0, 1.0, NS)
cx[NS // 2:] += 1.0
cxs = [int(v) for v in np.round(cx * 1024)]
CK, CH = 512, int(round(6.667 * 1024))


def ref_mul():
    u, out = 0, []
    for x in xs:
        u = ((BETA * u + 16384) >> 15) + x
        f = u >= THETA
        out.append(int(f))
        if f:
            u = URESET
    return out, u


def ref_shift():
    u, out = 0, []
    for x in xs:
        u = u - (u >> K) + x
        f = u >= THETA
        out.append(int(f))
        if f:
            u = URESET
    return out, u


def ref_cusum():
    s, out = 0, []
    for x in cxs:
        s = max(0, s + x - CK)
        f = s >= CH
        out.append(int(f))
        if f:
            s = 0
    return out, s


def ref_float():
    b, th, ur = np.float32(BETA / ONE), np.float32(15.0), np.float32(-5.0)
    u, out = np.float32(0.0), []
    for x in xs:
        u = np.float32(np.float32(b * u) + np.float32(x / ONE))
        f = u >= th
        out.append(int(f))
        if f:
            u = ur
    return out, float(u)


def run_step(emu, addr, init, seq, readback=1):
    emu.w32(DATA, init)
    fires, counts = [], []
    for x in seq:
        a0, n = emu.call(addr, [DATA, x])
        fires.append(a0)
        counts.append(n)
    return fires, counts, emu.r32(DATA, readback)[0]


results = {}
for key, march, mabi, defs, emulate, chips in VARIANTS:
    extra = ("-ffp-contract=off",) if "HAVE_F" in " ".join(defs) else ()
    syms, static, text = build(key, march, mabi, defs, extra)
    res = {"march": march, "abi": mabi, "chips": chips, "functions": {}}
    for name, (addr, size) in sorted(syms.items()):
        if name == "mul_by_q15":
            continue
        res["functions"][name] = {"bytes": size, "static_instr": len(static.get(name, []))}
    res["text_bytes"] = len(text)
    if emulate:
        emu = Emu(text)
        checks = {}
        # shift leak (memory k) and constant k
        for fn in ("lif_step_shift", "lif_step_shift_const"):
            fires, counts, uf = run_step(emu, syms[fn][0], [0, K, THETA, URESET], xs)
            rf, ru = ref_shift()
            checks[fn] = (fires == rf and uf == ru)
            res["functions"][fn].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
        fires, counts, sf = run_step(emu, syms["cusum_step"][0], [0, CK, CH], cxs)
        rf, rs = ref_cusum()
        checks["cusum_step"] = (fires == rf and sf == rs)
        res["functions"]["cusum_step"].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
        fires, counts, uf = run_step(emu, syms["lif_step_softmul"][0], [0, BETA, THETA, URESET], xs)
        rf, ru = ref_mul()
        checks["lif_step_softmul"] = (fires == rf and uf == ru)
        res["functions"]["lif_step_softmul"].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
        if "lif_step_mul" in syms:
            fires, counts, uf = run_step(emu, syms["lif_step_mul"][0], [0, BETA, THETA, URESET], xs)
            checks["lif_step_mul"] = (fires == rf and uf == ru)
            res["functions"]["lif_step_mul"].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
        if "lif_step_mulh" in syms:
            B32 = int(round(math.exp(-1.0 / 20.0) * (1 << 32)))
            emu.mu.mem_write(DATA, struct.pack("<iIii", 0, B32, THETA, URESET))
            fires, counts = [], []
            for x in xs:
                a0, n = emu.call(syms["lif_step_mulh"][0], [DATA, x])
                fires.append(a0)
                counts.append(n)
            uf = emu.r32(DATA, 1)[0]
            u, rf3 = 0, []
            for x in xs:
                u = ((u * B32) >> 32) + x
                f = u >= THETA
                rf3.append(int(f))
                if f:
                    u = URESET
            checks["lif_step_mulh"] = (fires == rf3 and uf == u)
            res["functions"]["lif_step_mulh"].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
            res["mulh_vs_q15_spike_diff"] = int(sum(a != b for a, b in zip(rf3, rf)))
        # layer of 64 neurons, 200 steps
        N = 64
        U, X, S, W = DATA + 0x1000, DATA + 0x2000, DATA + 0x3000, DATA + 0x4000
        lx = [[int(v) for v in np.round(rng.normal(0.55, 0.6, N) * ONE)] for _ in range(200)]
        # reference
        u_ref = [0] * N
        emu.w32(U, [0] * N)
        tot, ok = 0, True
        for row in lx:
            emu.w32(X, row)
            a0, n = emu.call(syms["lif_layer_shift"][0], [U, X, S, N, THETA, URESET])
            tot += n
            c = 0
            for i in range(N):
                v = u_ref[i] - (u_ref[i] >> K) + row[i]
                if v >= THETA:
                    v = URESET
                    c += 1
                u_ref[i] = v
            ok &= (a0 == c and emu.r32(U, N) == u_ref)
        checks["lif_layer_shift"] = ok
        res["functions"]["lif_layer_shift"]["dyn_per_neuron"] = tot / (200 * N)
        if "lif_layer_mul" in syms:
            u_ref = [0] * N
            emu.w32(U, [0] * N)
            tot, ok = 0, True
            for row in lx:
                emu.w32(X, row)
                a0, n = emu.call(syms["lif_layer_mul"][0], [U, X, S, N, BETA, THETA, URESET], nreg=(6 if mabi == "ilp32e" else 7))
                tot += n
                c = 0
                for i in range(N):
                    v = ((BETA * u_ref[i] + 16384) >> 15) + row[i]
                    if v >= THETA:
                        v = URESET
                        c += 1
                    u_ref[i] = v
                ok &= (a0 == c and emu.r32(U, N) == u_ref)
            checks["lif_layer_mul"] = ok
            res["functions"]["lif_layer_mul"]["dyn_per_neuron"] = tot / (200 * N)
        if "lif_layer_mulh" in syms:
            B32 = int(round(math.exp(-1.0 / 20.0) * (1 << 32)))
            CFG = DATA + 0x5000
            emu.mu.mem_write(CFG, struct.pack("<iIii", 0, B32, THETA, URESET))
            u_ref = [0] * N
            emu.w32(U, [0] * N)
            tot, ok = 0, True
            for row in lx:
                emu.w32(X, row)
                a0, n = emu.call(syms["lif_layer_mulh"][0], [U, X, S, N, CFG])
                tot += n
                c = 0
                for i in range(N):
                    v = ((u_ref[i] * B32) >> 32) + row[i]
                    if v >= THETA:
                        v = URESET
                        c += 1
                    u_ref[i] = v
                ok &= (a0 == c and emu.r32(U, N) == u_ref)
            checks["lif_layer_mulh"] = ok
            res["functions"]["lif_layer_mulh"]["dyn_per_neuron"] = tot / (200 * N)
        # accumulate: one weight column of 64 int8
        wcol = [int(v) for v in rng.integers(-128, 128, N)]
        emu.mu.mem_write(W, struct.pack("<%db" % N, *wcol))
        emu.w32(U, [0] * N)
        a0, n = emu.call(syms["lif_accumulate"][0], [U, W, N])
        checks["lif_accumulate"] = (emu.r32(U, N) == wcol)
        res["functions"]["lif_accumulate"]["dyn_per_synapse"] = n / N
        if "lif_step_f" in syms:
            try:
                emu.mu.mem_write(DATA, struct.pack("<4f", 0.0, BETA / ONE, 15.0, -5.0))
                fires, counts = [], []
                for x in xs:
                    a0, n = emu.call(syms["lif_step_f"][0], [DATA], fargs=[x / ONE])
                    fires.append(a0)
                    counts.append(n)
                uf = struct.unpack("<f", bytes(emu.mu.mem_read(DATA, 4)))[0]
                rf2, ru2 = ref_float()
                checks["lif_step_f"] = (fires == rf2 and uf == ru2)
                res["functions"]["lif_step_f"].update(dyn_mean=float(np.mean(counts)), dyn_max=int(max(counts)), dyn_min=int(min(counts)))
            except UcError as e:
                checks["lif_step_f"] = "emulator error: %s" % e
        res["bit_exact"] = checks
    results[key] = res

# does the multiply version need a library call on RV32EC without Zmmul?
asm = sh(["clang", "--target=riscv32-unknown-elf", "-march=rv32ec", "-mabi=ilp32e", "-O2", "-ffreestanding",
          "-fno-builtin", "-S", "lif_core.c", "-o", "-"])
m = re.search(r"lif_step_mul:.*?\.size\s+lif_step_mul", asm, re.S)
results["rv32ec_mul_libcall"] = sorted(set(re.findall(r"call\s+(\w+)", m.group(0)))) if m else None

# float with default contraction (fused multiply-add) for the instruction count only
_, st, _ = build("rv32imafc_fma", "rv32imafc", "ilp32f", ["-DHAVE_F"])
results["rv32imafc_fma_static"] = st.get("lif_step_f")
results["listing_rv32imc_mul"] = build("rv32imc", "rv32imc", "ilp32", [])[1]["lif_step_mul"]
results["listing_rv32ec_shift_const"] = build("rv32ec", "rv32ec", "ilp32e", ["-DNO_MUL"])[1]["lif_step_shift_const"]
results["listing_zicond_mul"] = build("rv32imac_zicond_zbb", "rv32imac_zicond_zbb", "ilp32", [])[1]["lif_step_mul"]
results["listing_zbb_cusum"] = build("rv32imac_b_zc", "rv32imac_zba_zbb_zbs_zbkb_zcb_zcmp", "ilp32", [])[1]["cusum_step"]
results["listing_rv32imc_mulh"] = build("rv32imc", "rv32imc", "ilp32", [])[1]["lif_step_mulh"]
results["listing_rv32imc_layer_mulh"] = build("rv32imc", "rv32imc", "ilp32", [])[1]["lif_layer_mulh"]
results["listing_rv32imc_cusum"] = build("rv32imc", "rv32imc", "ilp32", [])[1]["cusum_step"]
json.dump(results, open("rv_results.json", "w"), indent=1)
print(json.dumps(results, indent=1))
