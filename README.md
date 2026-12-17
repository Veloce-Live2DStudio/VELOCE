# VELOCE — Live2D Studio

VELOCE es un prototipo de escritorio para cargar y visualizar modelos Live2D. Está escrito en Rust, usa Live2D Cubism Native para leer modelos y `wgpu` para renderizarlos.

> **Estado:** versión de desarrollo y prueba. No es todavía un reemplazo de Live2D Cubism Editor ni una aplicación VTuber completa. Algunas funciones y el rendimiento pueden variar según el modelo y el equipo.

## Estado del proyecto

### Disponible en esta versión

- Carga de modelos Cubism desde `model3.json` y archivos ZIP.
- Arrastrar archivos o carpetas de modelos a la ventana.
- Biblioteca de modelos con búsqueda de subcarpetas y actualización automática. Las carpetas añadidas se recuerdan entre ejecuciones.
- Lectura de geometría, parámetros, máscaras, orden de dibujo y texturas PNG.
- Renderizado mediante `wgpu`, con mipmaps, máscaras alfa y MSAA cuando el adaptador lo permite.
- Seguimiento de cabeza y cuerpo al arrastrar, seguimiento ocular, respiración y parpadeo.
- Física secundaria aproximada basada en `physics3.json`.
- Selector de límite de 25, 30 o 60 FPS y contador de FPS medidos.
- Carga y actualización del modelo en un worker para mantener receptiva la ventana.

### Limitaciones conocidas

- La física secundaria es una aproximación propia; no es el simulador oficial de Cubism.
- No están implementados el tracking por cámara, la reproducción completa de motions y expresiones, la salida para OBS ni todas las funciones del editor oficial.
- El soporte de texturas de esta versión está limitado a PNG.
- La creación y subida final de recursos GPU se realiza en el hilo de renderizado y puede causar una pausa breve con modelos muy grandes.
- El soporte está configurado actualmente para Windows x64.
- La única GPU probada hasta ahora es una NVIDIA GeForce RTX 2060. No se ha establecido un requisito mínimo de GPU ni se han medido otras configuraciones.
- El límite de FPS es un máximo solicitado, no una garantía: el equipo puede renderizar por debajo de ese valor. En la prueba disponible se han observado alrededor de 40 FPS; el resultado depende del modelo, la resolución, los drivers y el hardware.

## Requisitos para ejecutar la versión de desarrollo

### Sistema y herramientas

- Windows de 64 bits.
- Rust estable con soporte para la edición 2024 de Rust (Rust 1.85 o posterior).
- Toolchain MSVC para `x86_64-pc-windows-msvc`.
- Visual Studio 2022 Build Tools o Visual Studio, con la carga **Desarrollo para el escritorio con C++**, MSVC y Windows SDK.
- Un adaptador gráfico compatible con `wgpu` y drivers actualizados. La aplicación solicita un adaptador de alto rendimiento; no se garantiza que todos los equipos lo proporcionen.

### Live2D Cubism Native SDK

El SDK no está incluido. Descarga y configura una versión de Cubism Native SDK 5 para Windows x64 de acuerdo con su licencia. El directorio debe contener:

```text
<CUBISM_SDK_ROOT>\Core\include\Live2DCubismCore.h
<CUBISM_SDK_ROOT>\Core\dll\windows\x86_64\Live2DCubismCore.lib
<CUBISM_SDK_ROOT>\Core\dll\windows\x86_64\Live2DCubismCore.dll
```

En PowerShell, configura la ruta antes de compilar:

```powershell
$env:CUBISM_SDK_ROOT = "D:\CubismSdk\CubismSdkForNative-5-r.5"
```

Este ajuste solo afecta a la sesión actual de PowerShell. Si abres otra terminal, configúralo de nuevo. Si no defines la variable, el crate busca el SDK en `D:\CubismSdk\CubismSdkForNative-5-r.5`.

El script de compilación enlaza Cubism Core y copia `Live2DCubismCore.dll` a las carpetas de salida de Cargo.

## Compilar y ejecutar

Abre PowerShell en la raíz del repositorio y configura `CUBISM_SDK_ROOT` como se indica arriba. Para comprobar y compilar el workspace:

```powershell
cargo check --workspace
```

Para iniciar la aplicación sin seleccionar un modelo desde la terminal:

```powershell
cargo run -p veloce-desktop
```

Para abrir directamente un modelo:

```powershell
cargo run -p veloce-desktop -- "C:\ruta\al\modelo\modelo.model3.json"
```

También puedes abrirlo desde **Abrir modelo / ZIP**, arrastrar el `model3.json` o un ZIP a la ventana, o usar **Añadir carpeta** para registrar una carpeta que contenga uno o varios modelos.

Los ZIP se extraen en:

```text
%LOCALAPPDATA%\VELOCE\models
```

El botón **Carpeta de modelos** abre esa ubicación. La aplicación también busca modelos en las carpetas añadidas y vuelve a escanearlas periódicamente. El archivo `%LOCALAPPDATA%\VELOCE\model-directories.json` guarda las rutas de esas carpetas.

Para cargar un modelo correctamente, conserva su estructura de archivos: los recursos indicados por `model3.json` (por ejemplo, `.moc3`, texturas PNG y archivos de física) deben existir en sus rutas relativas. El repositorio no incluye modelos de prueba.

## Ajustar la respuesta del movimiento

En `apps/veloce-desktop/src/main.rs`, al inicio del archivo, se pueden ajustar las constantes:

- `DRAG_STIFFNESS` y `DRAG_DAMPING`: respuesta de cabeza y cuerpo.
- `ROLL_STIFFNESS` y `ROLL_DAMPING`: inclinación.
- `PHYSICS_*`: respuesta de la física secundaria.

En general, una rigidez mayor responde más rápido; una amortiguación mayor reduce las oscilaciones y hace el movimiento más suave.

## Pruebas y utilidades

Ejecuta los tests principales:

```powershell
cargo test -p veloce-desktop -p veloce-renderer -p veloce-live2d --all-targets
```

Hay ejemplos para inspeccionar metadatos, geometría y orden de dibujo:

```powershell
cargo run -p veloce-live2d --example inspect_metadata -- "C:\ruta\al\modelo\modelo.moc3"
cargo run -p veloce-live2d --example inspect_geometry -- "C:\ruta\al\modelo\modelo.moc3"
cargo run -p veloce-live2d --example verify_render_sequence -- "C:\ruta\al\modelo\modelo.moc3"
```

## Solución de problemas

### `Cubism SDK file not found`

Comprueba que `CUBISM_SDK_ROOT` apunte a la raíz del SDK, no a `Core` ni a `include`. Verifica que existan el header, la biblioteca `.lib` y la DLL en las rutas indicadas.

### No se encuentra `Live2DCubismCore.dll`

Compila desde la raíz con Cargo y comprueba que el SDK sea de Windows x64. La DLL debe corresponder a la arquitectura del ejecutable; no mezcles binarios x86 y x64.

### No aparece el modelo o no carga

Selecciona el `model3.json` del modelo, no el `.moc3`. Revisa que estén presentes todos los recursos referenciados y que las texturas sean PNG. Para ZIP, confirma que incluya el modelo y sus recursos; por seguridad, se rechazan rutas de extracción que salgan de la carpeta de destino y archivos que excedan el límite de extracción de 2 GiB.

### Pantalla negra, error al crear el renderer o pocos FPS

Actualiza los drivers de la GPU y comprueba que Windows esté usando el adaptador de alto rendimiento. Seleccionar 60 FPS fija un objetivo máximo, no obliga al equipo a alcanzarlo. Modelos con muchas mallas, máscaras o texturas grandes pueden reducir los FPS y aumentar el tiempo de carga.

### La carga tarda o hay una pausa al cambiar de modelo

La lectura del modelo, la decodificación PNG y la actualización de Cubism se ejecutan en segundo plano. La preparación de recursos GPU sigue en el hilo de renderizado, por lo que modelos grandes todavía pueden ocasionar una pausa breve al terminar la carga.

## Licencia

El código de este repositorio se distribuye bajo la licencia MIT; consulta [LICENSE](./LICENSE). Esta licencia no cubre el SDK de Live2D Cubism ni los modelos, texturas u otros recursos de terceros, que conservan sus propios términos.

## Estructura del repositorio

- `apps/veloce-desktop`: aplicación de escritorio y controles.
- `crates/veloce-core`: inicialización del núcleo.
- `crates/veloce-model`: lectura de `model3.json`, recursos y texturas.
- `crates/veloce-live2d`: puente Rust/C++ a Cubism Core.
- `crates/veloce-renderer`: renderer `wgpu` y shaders WGSL.
- `tools/cubism-core-probe`: herramienta local de diagnóstico.

