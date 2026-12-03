<p align="center"><img src="packaging/lumen.png" width="96"></p>
<h1 align="center">Lumen</h1>
<p align="center"><b>Editor de fotos profesional, gratis y de código abierto.</b><br>
Máscaras con IA, revelado RAW y edición no destructiva: una alternativa libre a Lightroom.</p>

![Lumen](docs/mascaras.png)

## Descargar

Ve a **[Releases](../../releases/latest)** y descarga el instalador de tu sistema:

| Sistema | Archivo | Primera vez |
|---|---|---|
| Windows | `Lumen-Windows.zip` | Descomprime y abre `Lumen.exe`. Si aparece «Windows protegió su PC»: *Más información → Ejecutar de todas formas*. |
| macOS (M1–M4) | `Lumen-macOS-AppleSilicon.dmg` | Arrastra Lumen a Aplicaciones. Luego *clic derecho → Abrir* (la app no está firmada por Apple). |
| Linux | `Lumen-Linux.tar.gz` | Descomprime y ejecuta `Lumen/Lumen`. |

## Qué hace

**Máscaras (como Lightroom)**
- ✨ **Seleccionar sujeto con IA**: un clic y MobileSAM recorta el sujeto en local, sin internet. Clic derecho excluye zonas.
- 🖌️ **Pincel** con tamaño, difuminado y borrador (`Alt`).
- ➰ **Lazo** a mano alzada para sumar o restar zonas.
- ⭕ **Radial** y ▤ **degradado lineal**.
- Cada máscara se puede invertir o duplicar invertida (sujeto → fondo), combinar y regular con *Cantidad*.

**Revelado**
- Temperatura, matiz, exposición, contraste, altas luces, sombras, blancos, negros, textura, claridad, neblina, intensidad y saturación.
- Curva de tonos, mezcla de color HSL (8 colores) y gradación de color (sombras, medios y altas luces).
- Nitidez, reducción de ruido (luminancia y color), viñeta y grano.
- Recorte con proporciones fijas, regla de tercios y enderezado.
- Botón **Auto**, 11 ajustes preestablecidos con vista previa al pasar el ratón, y tus propios presets.

**Flujo de trabajo**
- Abre RAW (CR2, CR3, NEF, ARW, RAF, RW2, ORF, DNG…), JPEG, PNG y TIFF.
- No destructivo: los cambios se guardan solos en `foto.ext.lumen.json`. El original nunca se toca.
- Tira de miniaturas de la carpeta, historial con deshacer/rehacer, copiar y pegar ajustes, calificación con estrellas.
- Vista antes/después a pantalla completa o dividida con un divisor que se arrastra.
- Exporta a JPEG, TIFF de 16 bits o PNG, una foto o la carpeta entera, con opción de redimensionar.

| | |
|---|---|
| ![](docs/pincel.png) | ![](docs/lazo.png) |
| ![](docs/editar.png) | ![](docs/antes_despues.png) |

## Atajos

| Tecla | Acción | Tecla | Acción |
|---|---|---|---|
| `E` / `R` / `M` | Editar / Recortar / Máscaras | `Ctrl+Z` / `Ctrl+Shift+Z` | Deshacer / Rehacer |
| `B` / `L` | Pincel / Lazo | `[` `]` | Tamaño del pincel |
| `O` | Mostrar u ocultar la máscara | `Alt` o clic derecho | Restar / borrar |
| `\` | Ver el original | `Y` | Antes/después dividido |
| `Z` / `F` | Zoom 100% / Ajustar | `Espacio` + arrastrar | Desplazar la vista |
| `0`–`5` | Estrellas | `←` `→` | Foto anterior / siguiente |
| `Ctrl+Shift+C` / `V` | Copiar / pegar ajustes | `Ctrl+E` | Exportar |

Doble clic en un slider lo restablece. Con `Alt` presionado el slider se mueve con precisión fina.

## Para desarrolladores

```bash
git clone https://github.com/<usuario>/lumen.git && cd lumen
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m lumen                 # abre la app
pytest -q                       # tests
pyinstaller packaging/lumen.spec   # compila la app de escritorio
```

Para publicar una versión nueva, cambia `version` en `pyproject.toml` y ejecuta `bash publicar.sh`. GitHub Actions compila los instaladores y los publica en Releases.

| Módulo | Contenido |
|---|---|
| `lumen/adjust.py` | Motor de revelado en RGB lineal de 32 bits |
| `lumen/masks.py`, `lumen/ai.py` | Máscaras; IA MobileSAM en ONNX Runtime (el encoder se calcula una vez por foto y cada clic tarda ~20–200 ms) |
| `lumen/document.py` | Capas, recorte y formato `.lumen.json` |
| `lumen/ui/` | Interfaz Qt: lienzo animado, paneles, widgets propios |
| `tools/export_sam_onnx.py` | Regenera los modelos ONNX |

Licencia MIT. Modelo de IA: MobileSAM (Apache-2.0). Tipografía: Inter (OFL).
