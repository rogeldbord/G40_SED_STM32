#!/usr/bin/env python3
import argparse
import struct
import sys

import numpy as np
from PIL import Image

W, H = 320, 240
HDR_LEN = 16
PIX_LEN = W * H * 3
MAGIC = b"\xA5\x5A"
TIPO_RGB888 = 0x01
VERSION = 0x01

# Bits del byte de modo
M_BRILLO = 0x07
M_BN = 0x08
M_DITHER = 0x10
M_BYPASS = 0x20

BAYER = np.array([[0, 8, 2, 10],
                  [12, 4, 14, 6],
                  [3, 11, 1, 9],
                  [15, 7, 13, 5]], dtype=np.int32)


# ----------------------------------------------------------------------------
# CRC16-CCITT (variante "FALSE"): igual que en C (STM32) y en VHDL (FPGA)
# ----------------------------------------------------------------------------
def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc


# ----------------------------------------------------------------------------
# Reciproco que usa la FPGA (misma ROM en hdr_params.vhd)
#   recip(d) = round(65280 / d) = round(255 * 256 / d),  recip(0) = 65535
# ----------------------------------------------------------------------------
def recip(d: int) -> int:
    if d <= 0:
        return 65535
    return min(65535, (65280 + d // 2) // d)


def gain_from_base(base: int) -> int:
    """Ganancia U4.8 de 12 bits a partir del color base (saturada a 4095)."""
    return min(4095, recip(base))


def levels_k(lo: int, hi: int):
    """Devuelve (lo, K) tal como los calcula la FPGA. Si hi <= lo: identidad."""
    if hi <= lo:
        return 0, 256
    return lo, recip(hi - lo)


# ----------------------------------------------------------------------------
# Modelo bit a bit del pipeline de la FPGA (fase 3 + etapa de niveles)
# ----------------------------------------------------------------------------
def pipeline_model(neg: np.ndarray, base, modo: int, lo: int, hi: int,
                   pantalla: bool = False) -> np.ndarray:
    """neg: HxWx3 uint8 (negativo). Devuelve RGB444 (valores 0..15).
    pantalla=False: un valor por pixel de memoria (320x240), dithering con la
                    esquina superior izquierda de cada bloque 2x2.
    pantalla=True:  640x480 exacto, como sale por VGA (cada pixel se repite 2x2
                    y el umbral de Bayer depende de la coordenada de pantalla)."""
    if pantalla:
        neg = neg.repeat(2, axis=0).repeat(2, axis=1)
    n = neg.astype(np.int64)
    bypass = bool(modo & M_BYPASS)
    if bypass:
        p = n.copy()
    else:
        gains = np.array([gain_from_base(b) for b in base], dtype=np.int64)
        t = np.minimum(255, (n * gains + 128) >> 8)
        p = 255 - t
        # Niveles
        l, k = levels_k(lo, hi)
        d = np.maximum(p - l, 0)
        p = np.minimum(255, (d * k + 128) >> 8)
        # Blanco y negro
        if modo & M_BN:
            y = (77 * p[..., 0] + 150 * p[..., 1] + 29 * p[..., 2]) >> 8
            p = np.stack([y, y, y], -1)
        # Brillo
        p = np.minimum(255, p + 8 * (modo & M_BRILLO))
    # Cuantizacion a 4 bits con dithering opcional (Bayer con coordenadas de pantalla)
    if modo & M_DITHER:
        yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
        esc = 1 if pantalla else 2
        thr = BAYER[(esc * yy) % 4, (esc * xx) % 4][..., None]
        q = (p + thr) >> 4
    else:
        q = p >> 4
    return np.minimum(15, q).astype(np.uint8)


# ----------------------------------------------------------------------------
# Cabecera
# ----------------------------------------------------------------------------
def build_header(base, modo: int, lo: int, hi: int) -> bytes:
    body = MAGIC + struct.pack(">BBHHBBBBBB", TIPO_RGB888, VERSION, W, H,
                               base[0], base[1], base[2], modo & 0x3F, lo, hi)
    assert len(body) == 14
    return body + struct.pack(">H", crc16_ccitt(body))


def parse_header(h: bytes) -> dict:
    if len(h) < HDR_LEN:
        raise ValueError("cabecera incompleta")
    if h[0:2] != MAGIC:
        raise ValueError(f"magic incorrecto: {h[0:2].hex()}")
    tipo, ver, w, hh, r, g, b, modo, lo, hi, crc = struct.unpack(">BBHHBBBBBBH", h[2:16])
    calc = crc16_ccitt(h[0:14])
    if calc != crc:
        raise ValueError(f"CRC de cabecera incorrecto: leido {crc:04X}, calculado {calc:04X}")
    return dict(tipo=tipo, version=ver, ancho=w, alto=hh, base=(r, g, b),
                modo=modo, lo=lo, hi=hi, crc=crc)


# ----------------------------------------------------------------------------
# Imagen
# ----------------------------------------------------------------------------
def load_negative(path: str) -> np.ndarray:
    """Abre la foto del negativo, recorta al centro a 4:3 y la escala a 320x240."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w * 3 > h * 4:            # mas ancha que 4:3
        nw = h * 4 // 3
        x0 = (w - nw) // 2
        im = im.crop((x0, 0, x0 + nw, h))
    elif w * 3 < h * 4:          # mas alta que 4:3
        nh = w * 3 // 4
        y0 = (h - nh) // 2
        im = im.crop((0, y0, w, y0 + nh))
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def measure_base(neg: np.ndarray, roi=None):
    """Color de la mascara naranja.
    Con roi (x, y, w, h): mediana de esa zona (pelicula sin exponer).
    Sin roi: percentil 99,5 de cada canal (la zona mas clara del negativo)."""
    if roi:
        x, y, w, h = roi
        zona = neg[y:y + h, x:x + w].reshape(-1, 3)
        base = np.median(zona, axis=0)
    else:
        base = np.percentile(neg.reshape(-1, 3), 99.5, axis=0)
    return tuple(int(max(1, min(255, round(v)))) for v in base)


def auto_levels(neg: np.ndarray, base):
    """lo/hi sobre el positivo invertido: percentiles 0,5 y 99,5 de todos los canales."""
    gains = np.array([gain_from_base(b) for b in base], dtype=np.int64)
    p = 255 - np.minimum(255, (neg.astype(np.int64) * gains + 128) >> 8)
    lo = int(np.percentile(p, 0.5))
    hi = int(np.percentile(p, 99.5))
    if hi - lo < 16:             # imagen casi plana: no estirar
        return 0, 255
    return lo, hi


def to_rgb888(q444: np.ndarray) -> np.ndarray:
    return (q444.astype(np.uint16) * 17).astype(np.uint8)


def save_preview(neg, base, modo, lo, hi, path):
    out = to_rgb888(pipeline_model(neg, base, modo, lo, hi, pantalla=True))
    Image.fromarray(out).save(path)


def read_bin(path):
    data = open(path, "rb").read()
    if len(data) != HDR_LEN + PIX_LEN:
        raise ValueError(f"tamano {len(data)} B, se esperaban {HDR_LEN + PIX_LEN} B")
    hdr = parse_header(data[:HDR_LEN])
    if (hdr["ancho"], hdr["alto"]) != (W, H):
        raise ValueError(f"tamano de imagen {hdr['ancho']}x{hdr['alto']} no soportado")
    neg = np.frombuffer(data[HDR_LEN:], dtype=np.uint8).reshape(H, W, 3)
    return hdr, neg


# ----------------------------------------------------------------------------
# Comandos
# ----------------------------------------------------------------------------
def parse_triplet(s):
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 3 or not all(0 <= x <= 255 for x in v):
        raise argparse.ArgumentTypeError("formato R,G,B con valores 0..255")
    return v


def cmd_convertir(a):
    neg = load_negative(a.entrada)
    base = a.base if a.base else measure_base(neg, a.roi)
    if a.niveles == "auto":
        lo, hi = auto_levels(neg, base)
    elif a.niveles == "none":
        lo, hi = 0, 255
    else:
        lo, hi = (int(x) for x in a.niveles.split(","))
    modo = (a.brillo & M_BRILLO) | (M_BN if a.bn else 0) | (M_DITHER if a.dither else 0)
    hdr = build_header(base, modo, lo, hi)
    with open(a.salida, "wb") as f:
        f.write(hdr)
        f.write(neg.tobytes())
    g = [gain_from_base(b) for b in base]
    print(f"{a.salida}: {HDR_LEN + PIX_LEN} B")
    print(f"  base R,G,B = {base}   ganancias U4.8 = {g}")
    print(f"  niveles lo,hi = {lo},{hi}   modo = 0x{modo:02X}")
    print(f"  cabecera = {hdr.hex(' ').upper()}")
    if a.preview:
        save_preview(neg, base, modo, lo, hi, a.preview)
        print(f"  previsualizacion: {a.preview}")


def cmd_comprobar(a):
    hdr, neg = read_bin(a.fichero)
    print(f"{a.fichero}: OK")
    for k, v in hdr.items():
        print(f"  {k:8s} {v if k != 'crc' else hex(v)}")
    if a.preview:
        save_preview(neg, hdr["base"], hdr["modo"], hdr["lo"], hdr["hi"], a.preview)
        print(f"  previsualizacion: {a.preview}")


def cmd_vectores(a):
    """Primera linea: 'base_r base_g base_b modo lo hi' (decimal).
    Despues una linea por pixel: 'NNNNNN QQQ' (entrada RGB888 y salida RGB444 esperada, hex).
    El dithering usa (xl, yl) = (2x mod 4, 2y mod 4). Lo lee tb_vectores_python.vhd."""
    hdr, neg = read_bin(a.fichero)
    q = pipeline_model(neg, hdr["base"], hdr["modo"], hdr["lo"], hdr["hi"])
    with open(a.salida, "w") as f:
        r, g, b = hdr["base"]
        f.write(f"{r} {g} {b} {hdr['modo']} {hdr['lo']} {hdr['hi']}\n")
        for y in range(H):
            for x in range(W):
                r, g, b = neg[y, x]
                qr, qg, qb = q[y, x]
                f.write(f"{r:02X}{g:02X}{b:02X} {qr:X}{qg:X}{qb:X}\n")
    print(f"{a.salida}: {W * H} vectores")


def cmd_test(_a):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  OK   " if cond else "  FALLO ") + msg)
        ok &= cond

    check(crc16_ccitt(b"123456789") == 0x29B1, "CRC16-CCITT('123456789') = 0x29B1")
    check([gain_from_base(b) for b in (151, 72, 37)] == [432, 907, 1764],
          "ganancias de la Kodak (151,72,37) -> 432, 907, 1764 (igual que img_pkg)")
    check([gain_from_base(b) for b in (235, 150, 85)] == [278, 435, 768],
          "ganancias de la escena sintetica -> 278, 435, 768 (igual que fb_pkg)")
    check(levels_k(0, 255) == (0, 256), "niveles 0..255 -> K = 256 (identidad)")
    p = np.arange(256)
    _, k = levels_k(0, 255)
    check(np.array_equal(np.minimum(255, (p * k + 128) >> 8), p), "identidad exacta en los 256 valores")
    h = build_header((151, 72, 37), 0x13, 10, 240)
    hp = parse_header(h)
    check(len(h) == 16 and hp["base"] == (151, 72, 37) and hp["modo"] == 0x13
          and (hp["lo"], hp["hi"]) == (10, 240), "cabecera: construir y leer")
    bad = bytearray(h)
    bad[9] ^= 1
    try:
        parse_header(bytes(bad))
        check(False, "cabecera corrupta detectada")
    except ValueError:
        check(True, "cabecera corrupta detectada")
    print("TODO OK" if ok else "HAY FALLOS")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Conversor de negativos al formato de la SD")
    sp = ap.add_subparsers(dest="cmd", required=True)

    c = sp.add_parser("convertir", help="foto del negativo -> .bin")
    c.add_argument("entrada")
    c.add_argument("-o", "--salida", required=True)
    c.add_argument("--base", type=parse_triplet, help="color base R,G,B (si no, se mide)")
    c.add_argument("--roi", type=lambda s: tuple(int(x) for x in s.split(",")),
                   help="zona sin exponer x,y,w,h para medir la base")
    c.add_argument("--niveles", default="auto", help="auto | none | LO,HI")
    c.add_argument("--brillo", type=int, default=0, choices=range(8))
    c.add_argument("--bn", action="store_true")
    c.add_argument("--dither", action="store_true")
    c.add_argument("--preview", help="PNG 640x480 con lo que mostrara la FPGA")
    c.set_defaults(f=cmd_convertir)

    c = sp.add_parser("comprobar", help="valida un .bin")
    c.add_argument("fichero")
    c.add_argument("--preview")
    c.set_defaults(f=cmd_comprobar)

    c = sp.add_parser("vectores", help="salida esperada de la FPGA para un .bin")
    c.add_argument("fichero")
    c.add_argument("-o", "--salida", required=True)
    c.set_defaults(f=cmd_vectores)

    c = sp.add_parser("test", help="autocomprobaciones")
    c.set_defaults(f=cmd_test)

    a = ap.parse_args()
    r = a.f(a)
    sys.exit(r or 0)


if __name__ == "__main__":
    main()
