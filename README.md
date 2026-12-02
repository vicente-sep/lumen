# Lumen

Editor de fotos no destructivo con máscaras estilo Lightroom:

- **Sujeto con IA**: un clic sobre el sujeto y Segment Anything (MobileSAM) lo recorta. Clic derecho excluye zonas.
- **Radial**, **degradado lineal**, **pincel** (con borrador) y **rango de luminancia**.
- Las capas se combinan (sumar/restar/intersectar) y se pueden **invertir** (p. ej. sujeto → fondo).
- Ajustes globales y por capa: exposición, contraste, altas luces, sombras, blancos, negros, temperatura, matiz, intensidad, saturación, claridad y nitidez.
- Procesado en RGB lineal de 32 bits. Abre RAW (CR2/CR3/NEF/ARW/RAF/DNG…) vía LibRaw y exporta JPEG o TIFF de 16 bits.
- No destructivo: la edición vive en `foto.jpg.lumen.json` y el original nunca se toca.

![antes / después](docs/tortola_antes_despues.jpg)

## Instalación

```bash
git clone https://github.com/<tu-usuario>/lumen.git
cd lumen
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

La primera máscara de sujeto descarga `mobile_sam.pt` (~40 MB) automáticamente.

## Uso

```bash
lumen gui foto.ARW                 # editor gráfico
lumen render foto.jpg -o out.jpg   # aplica foto.jpg.lumen.json y exporta
lumen render foto.jpg -e examples/tortola.lumen.json -o out.tif
lumen mask foto.jpg -e edicion.json -o mascaras/   # exporta cada máscara como PNG
```

**En el editor:** `+ Sujeto IA` → clic sobre el ave (clic der = excluir) → mueve los sliders.
`Duplicar invertida` crea la capa de fondo. `O` muestra u oculta la máscara, `\` alterna antes/después,
`Ctrl+S` guarda la edición y `Ctrl+E` exporta a resolución completa.

## Estructura

| Archivo | Qué hace |
|---|---|
| `lumen/imageio.py` | Carga RAW/JPEG a RGB lineal y exporta |
| `lumen/adjust.py` | Motor de ajustes |
| `lumen/masks.py` | Máscaras: IA, radial, lineal, pincel y luminancia |
| `lumen/document.py` | Capas, render y sidecar JSON |
| `lumen/gui.py` | Interfaz PySide6 |
| `lumen/cli.py` | Línea de comandos |

## Hoja de ruta

- Pipeline en GPU (wgpu/OpenGL) para sliders en tiempo real con RAW de 40+ MP
- Perfiles de cámara DCP y corrección de lente (lensfun)
- Curvas, HSL por color y reducción de ruido
- Catálogo con miniaturas, ratings y copiar/pegar ajustes
