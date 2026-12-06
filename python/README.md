# Conversor de negativos (Python)

Script para preparar las imágenes de la SD y comprobar el procesado de la FPGA.

## Qué hace

- Recorta la foto del negativo a 4:3 y la escala a 320x240.
- Mide el color base de la película (la máscara naranja) para que la FPGA calcule las ganancias.
- Calcula los niveles (lo, hi) para el contraste.
- Genera el `.bin` para la SD: cabecera de 16 B + 230 400 B de píxeles RGB.
- Saca una previsualización de cómo se verá por VGA, con las mismas operaciones que el pipeline de la FPGA.
- Genera los vectores para comparar la salida de la FPGA en simulación píxel a píxel.

## Cabecera

| Bytes | Campo |
|---|---|
| 0-1 | A5 5A |
| 2 | tipo (01 = RGB888) |
| 3 | versión (01) |
| 4-5 | ancho (320) |
| 6-7 | alto (240) |
| 8-10 | color base R, G, B |
| 11 | modo: bits 2..0 brillo, 3 B/N, 4 dithering, 5 bypass |
| 12 | nivel lo |
| 13 | nivel hi |
| 14-15 | CRC16-CCITT de los bytes 0-13 (0x1021, inicial 0xFFFF) |

Los campos de 2 bytes van en big endian.

## Uso

Necesita `numpy` y `pillow` (vienen con Anaconda).

```
python negativo_sd.py test
python negativo_sd.py convertir foto.jpg -o FOTO01.BIN --preview foto_vga.png
python negativo_sd.py comprobar FOTO01.BIN
python negativo_sd.py vectores FOTO01.BIN -o vectores.txt
```

Opciones de `convertir`: `--base R,G,B` para dar el color base a mano, `--roi x,y,w,h` para medirlo en una zona concreta, `--niveles auto|none|LO,HI`, `--brillo 0..7`, `--bn` y `--dither`.

Los nombres de los `.bin` en formato 8.3 (por ejemplo `FOTO01.BIN`) para que los lea FatFs.
