# VELOCE — Live 2D Studio

Proyecto en desarrollo para cargar y renderizar modelos Live2D con Rust, Cubism Native y `wgpu`.

## Estado actual

La prioridad es completar el renderizado correcto de modelos Cubism. El proyecto ya puede leer metadatos, cargar el modelo MOC mediante Cubism Core, extraer geometría y texturas, y preparar los recursos para GPU. El clipping y las máscaras de Cubism todavía están pendientes, así que algunos modelos pueden verse incompletos o incorrectos.

## Estructura

- `apps/veloce-desktop`: aplicación de escritorio.
- `crates/veloce-core`: inicialización del núcleo.
- `crates/veloce-model`: lectura de `.model3.json` y texturas.
- `crates/veloce-live2d`: puente Rust/C++ hacia Cubism Core.
- `crates/veloce-renderer`: renderizado con `wgpu` y shaders WGSL.
- `tools/cubism-core-probe`: herramienta de diagnóstico local.

## Requisitos

- Windows x64.
- Rust instalado mediante `rustup`.
- Live2D Cubism Native SDK 5 para Windows x64. El SDK no se incluye en este repositorio.

Configura `CUBISM_SDK_ROOT` para que apunte a la carpeta raíz del SDK. En PowerShell, por ejemplo:

```powershell
$env:CUBISM_SDK_ROOT = "D:\CubismSdk\CubismSdkForNative-5-r.5"
```

El valor predeterminado configurado por el crate es `D:\CubismSdk\CubismSdkForNative-5-r.5`. El SDK debe contener `Core\include\Live2DCubismCore.h` y `Core\dll\windows\x86_64\Live2DCubismCore.lib` y `.dll`.

## Compilar y ejecutar

Desde la raíz del repositorio:

```powershell
cargo check --workspace
cargo run -p veloce-desktop -- "C:\ruta\al\modelo\modelo.model3.json"
```

Los archivos del modelo Live2D deben estar en sus rutas originales junto al `.model3.json`. No se incluyen modelos de prueba en el repositorio.

## Ejemplos de inspección

```powershell
cargo run -p veloce-live2d --example inspect_metadata -- "C:\ruta\al\modelo\modelo.moc3"
cargo run -p veloce-live2d --example inspect_geometry -- "C:\ruta\al\modelo\modelo.moc3"
cargo run -p veloce-live2d --example verify_render_sequence -- "C:\ruta\al\modelo\modelo.moc3"
```

