use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

pub const LIVE2D_MODULE_NAME: &str = "VELOCE Live2D Runtime";

unsafe extern "C" {
    fn veloce_cubism_last_error() -> *const c_char;
    fn veloce_cubism_load(path: *const c_char) -> *mut c_void;
    fn veloce_cubism_destroy(handle: *mut c_void);

    fn veloce_cubism_core_version(handle: *const c_void) -> u32;
    fn veloce_cubism_moc_version(handle: *const c_void) -> u32;

    fn veloce_cubism_parameter_count(handle: *const c_void) -> c_int;
    fn veloce_cubism_parameter_id_length(handle: *const c_void, parameter_index: c_int) -> c_int;
    fn veloce_cubism_copy_parameter_id(
        handle: *const c_void,
        parameter_index: c_int,
        output: *mut c_char,
        output_capacity: c_int,
    ) -> c_int;
    fn veloce_cubism_parameter_value(
        handle: *const c_void,
        parameter_index: c_int,
        value_kind: c_int,
    ) -> f32;
    fn veloce_cubism_set_parameter_value(
        handle: *mut c_void,
        parameter_index: c_int,
        value: f32,
    ) -> c_int;
    fn veloce_cubism_update_model(handle: *mut c_void) -> c_int;
    fn veloce_cubism_part_count(handle: *const c_void) -> c_int;
    fn veloce_cubism_drawable_count(handle: *const c_void) -> c_int;

    fn veloce_cubism_drawable_vertex_count(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_index_count(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_copy_vertices(
        handle: *const c_void,
        drawable_index: c_int,
        output: *mut f32,
        output_float_count: c_int,
    ) -> c_int;

    fn veloce_cubism_copy_drawable_frame(
        handle: *const c_void,
        drawable_index: c_int,
        positions: *mut f32,
        position_float_capacity: c_int,
        dynamic_flags: *mut c_int,
        opacity: *mut f32,
        multiply_color: *mut f32,
        screen_color: *mut f32,
    ) -> c_int;

    fn veloce_cubism_copy_uvs(
        handle: *const c_void,
        drawable_index: c_int,
        output: *mut f32,
        output_float_count: c_int,
    ) -> c_int;

    fn veloce_cubism_copy_indices(
        handle: *const c_void,
        drawable_index: c_int,
        output: *mut u16,
        output_index_count: c_int,
    ) -> c_int;

    fn veloce_cubism_drawable_id_length(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_copy_drawable_id(
        handle: *const c_void,
        drawable_index: c_int,
        output: *mut c_char,
        output_capacity: c_int,
    ) -> c_int;

    fn veloce_cubism_drawable_texture_index(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_draw_order(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_blend_mode(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_parent_part(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_mask_count(handle: *const c_void, drawable_index: c_int) -> c_int;

    fn veloce_cubism_drawable_flags(
        handle: *const c_void,
        drawable_index: c_int,
        dynamic: c_int,
    ) -> c_int;

    fn veloce_cubism_drawable_opacity(handle: *const c_void, drawable_index: c_int) -> f32;

    fn veloce_cubism_copy_drawable_masks(
        handle: *const c_void,
        drawable_index: c_int,
        output: *mut c_int,
        output_capacity: c_int,
    ) -> c_int;

    fn veloce_cubism_copy_render_orders(
        handle: *const c_void,
        output: *mut c_int,
        output_capacity: c_int,
    ) -> c_int;

    fn veloce_cubism_copy_drawable_color(
        handle: *const c_void,
        drawable_index: c_int,
        screen_color: c_int,
        output: *mut f32,
        output_capacity: c_int,
    ) -> c_int;
}

#[derive(Debug, Clone)]
pub struct DrawableGeometry {
    pub positions: Vec<[f32; 2]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct DrawableMetadata {
    pub id: String,
    pub texture_index: i32,
    pub draw_order: i32,
    pub blend_mode: i32,
    pub parent_part_index: i32,
    pub constant_flags: u8,
    pub dynamic_flags: u8,
    pub opacity: f32,
    pub masks: Vec<i32>,
    pub multiply_color: [f32; 4],
    pub screen_color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct Drawable {
    pub index: usize,
    pub geometry: DrawableGeometry,
    pub metadata: DrawableMetadata,
}

#[derive(Debug, Clone)]
pub struct DrawableFrame {
    pub index: usize,
    pub index_count: usize,
    pub positions: Vec<[f32; 2]>,
    pub dynamic_flags: u8,
    pub opacity: f32,
    pub multiply_color: [f32; 4],
    pub screen_color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct CubismParameter {
    pub index: usize,
    pub id: String,
    pub value: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub default_value: f32,
}

pub struct CubismModel {
    handle: *mut c_void,
}

impl CubismModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();

        let path_string = path.to_str().context("Model path is not valid UTF-8")?;

        let path_c = CString::new(path_string).context("Model path contains a null byte")?;

        let handle = unsafe { veloce_cubism_load(path_c.as_ptr()) };

        if handle.is_null() {
            let error = unsafe {
                let ptr = veloce_cubism_last_error();

                if ptr.is_null() {
                    "Unknown Cubism error".to_owned()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };

            bail!("Cubism model loading failed: {error}");
        }

        Ok(Self { handle })
    }

    pub fn core_version(&self) -> u32 {
        unsafe { veloce_cubism_core_version(self.handle) }
    }

    pub fn moc_version(&self) -> u32 {
        unsafe { veloce_cubism_moc_version(self.handle) }
    }

    pub fn parameter_count(&self) -> Result<usize> {
        self.read_count(unsafe { veloce_cubism_parameter_count(self.handle) })
    }

    pub fn parameters(&self) -> Result<Vec<CubismParameter>> {
        let count = self.parameter_count()?;
        let mut parameters = Vec::with_capacity(count);

        for parameter_index in 0..count {
            let index = c_int::try_from(parameter_index)
                .context("Parameter index exceeds native integer range")?;
            let id_length = unsafe { veloce_cubism_parameter_id_length(self.handle, index) };

            if id_length < 0 {
                bail!("Could not read Cubism parameter ID at index {parameter_index}");
            }

            let capacity = id_length
                .checked_add(1)
                .ok_or_else(|| anyhow!("Cubism parameter ID length overflow"))?;
            let mut id_buffer = vec![0 as c_char; capacity as usize];
            let copied_id = unsafe {
                veloce_cubism_copy_parameter_id(
                    self.handle,
                    index,
                    id_buffer.as_mut_ptr(),
                    capacity,
                )
            };

            if copied_id != id_length {
                bail!("Could not copy Cubism parameter ID at index {parameter_index}");
            }

            let id = unsafe { CStr::from_ptr(id_buffer.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let read_value = |value_kind: c_int, field: &str| -> Result<f32> {
                let value =
                    unsafe { veloce_cubism_parameter_value(self.handle, index, value_kind) };

                if !value.is_finite() {
                    bail!("Could not read Cubism parameter {field} for {id}");
                }

                Ok(value)
            };

            let value = read_value(0, "value")?;
            let minimum = read_value(1, "minimum")?;
            let maximum = read_value(2, "maximum")?;
            let default_value = read_value(3, "default")?;

            if minimum > maximum || default_value < minimum || default_value > maximum {
                bail!("Cubism parameter {id} has an invalid value range");
            }

            parameters.push(CubismParameter {
                index: parameter_index,
                id,
                value,
                minimum,
                maximum,
                default_value,
            });
        }

        Ok(parameters)
    }

    pub fn set_parameter_value(&mut self, parameter_index: usize, value: f32) -> Result<()> {
        let count = self.parameter_count()?;

        if parameter_index >= count {
            bail!("Parameter index {parameter_index} is out of range (count: {count})");
        }

        if !value.is_finite() {
            bail!("Cubism parameter value must be finite");
        }

        let index = c_int::try_from(parameter_index)
            .context("Parameter index exceeds native integer range")?;
        let result = unsafe { veloce_cubism_set_parameter_value(self.handle, index, value) };

        if result != 0 {
            bail!("Could not set Cubism parameter at index {parameter_index}");
        }

        Ok(())
    }

    pub fn update(&mut self) -> Result<()> {
        let result = unsafe { veloce_cubism_update_model(self.handle) };

        if result != 0 {
            bail!("Could not update Cubism model");
        }

        Ok(())
    }

    pub fn part_count(&self) -> Result<usize> {
        self.read_count(unsafe { veloce_cubism_part_count(self.handle) })
    }

    pub fn drawable_count(&self) -> Result<usize> {
        self.read_count(unsafe { veloce_cubism_drawable_count(self.handle) })
    }

    pub fn render_orders(&self) -> Result<Vec<i32>> {
        let count = self.drawable_count()?;

        let capacity =
            c_int::try_from(count).context("Drawable count exceeds the C integer range")?;

        let mut orders = vec![0 as c_int; count];

        let written =
            unsafe { veloce_cubism_copy_render_orders(self.handle, orders.as_mut_ptr(), capacity) };

        if written != capacity {
            bail!("Could not read Cubism render orders: expected {capacity}, got {written}");
        }

        Ok(orders)
    }

    pub fn drawable_geometry(&self, drawable_index: usize) -> Result<DrawableGeometry> {
        let drawable_count = self.drawable_count()?;

        if drawable_index >= drawable_count {
            bail!(
                "Drawable index {drawable_index} is out of range \
                 (count: {drawable_count})"
            );
        }

        let index = c_int::try_from(drawable_index)
            .context("Drawable index exceeds native integer range")?;

        let vertex_count =
            self.read_count(unsafe { veloce_cubism_drawable_vertex_count(self.handle, index) })?;

        let index_count =
            self.read_count(unsafe { veloce_cubism_drawable_index_count(self.handle, index) })?;

        let float_count = vertex_count
            .checked_mul(2)
            .ok_or_else(|| anyhow!("Vertex buffer size overflow"))?;

        let native_float_count =
            c_int::try_from(float_count).context("Vertex buffer exceeds native integer range")?;

        let native_index_count =
            c_int::try_from(index_count).context("Index buffer exceeds native integer range")?;

        let mut raw_positions = vec![0.0f32; float_count];
        let mut raw_uvs = vec![0.0f32; float_count];
        let mut indices = vec![0u16; index_count];

        let copied_positions = unsafe {
            veloce_cubism_copy_vertices(
                self.handle,
                index,
                raw_positions.as_mut_ptr(),
                native_float_count,
            )
        };

        if copied_positions != native_float_count {
            bail!("Failed to copy drawable vertex positions");
        }

        let copied_uvs = unsafe {
            veloce_cubism_copy_uvs(self.handle, index, raw_uvs.as_mut_ptr(), native_float_count)
        };

        if copied_uvs != native_float_count {
            bail!("Failed to copy drawable UV coordinates");
        }

        let copied_indices = unsafe {
            veloce_cubism_copy_indices(self.handle, index, indices.as_mut_ptr(), native_index_count)
        };

        if copied_indices != native_index_count {
            bail!("Failed to copy drawable triangle indices");
        }

        let positions = raw_positions
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect();

        let uvs = raw_uvs
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect();

        Ok(DrawableGeometry {
            positions,
            uvs,
            indices,
        })
    }

    pub fn drawable_metadata(&self, drawable_index: usize) -> Result<DrawableMetadata> {
        let drawable_count = self.drawable_count()?;

        if drawable_index >= drawable_count {
            bail!(
                "Drawable index {drawable_index} is out of range \
                 (count: {drawable_count})"
            );
        }

        let index = c_int::try_from(drawable_index)
            .context("Drawable index exceeds native integer range")?;

        let id_length = unsafe { veloce_cubism_drawable_id_length(self.handle, index) };

        if id_length < 0 {
            bail!("Could not read drawable ID");
        }

        let capacity = id_length
            .checked_add(1)
            .ok_or_else(|| anyhow!("Drawable ID length overflow"))?;

        let mut id_buffer = vec![0 as c_char; capacity as usize];

        let copied_id = unsafe {
            veloce_cubism_copy_drawable_id(self.handle, index, id_buffer.as_mut_ptr(), capacity)
        };

        if copied_id != id_length {
            bail!("Could not copy drawable ID");
        }

        let id = unsafe { CStr::from_ptr(id_buffer.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let read_int = |value: c_int, field: &str| -> Result<i32> {
            if value < 0 {
                bail!("Could not read drawable {field}");
            }
            Ok(value)
        };

        let texture_index = read_int(
            unsafe { veloce_cubism_drawable_texture_index(self.handle, index) },
            "texture index",
        )?;

        let draw_order = read_int(
            unsafe { veloce_cubism_drawable_draw_order(self.handle, index) },
            "draw order",
        )?;

        let blend_mode = read_int(
            unsafe { veloce_cubism_drawable_blend_mode(self.handle, index) },
            "blend mode",
        )?;

        let parent_part_index = unsafe { veloce_cubism_drawable_parent_part(self.handle, index) };

        if parent_part_index < -1 {
            bail!("Could not read drawable parent part");
        }

        let constant_flags = read_int(
            unsafe { veloce_cubism_drawable_flags(self.handle, index, 0) },
            "constant flags",
        )?;

        let dynamic_flags = read_int(
            unsafe { veloce_cubism_drawable_flags(self.handle, index, 1) },
            "dynamic flags",
        )?;

        let constant_flags =
            u8::try_from(constant_flags).context("Invalid constant drawable flags")?;

        let dynamic_flags =
            u8::try_from(dynamic_flags).context("Invalid dynamic drawable flags")?;

        let opacity = unsafe { veloce_cubism_drawable_opacity(self.handle, index) };

        if !opacity.is_finite() {
            bail!("Drawable opacity is not finite");
        }

        let mask_count = read_int(
            unsafe { veloce_cubism_drawable_mask_count(self.handle, index) },
            "mask count",
        )?;

        let mut masks = vec![0 as c_int; mask_count as usize];

        let copied_masks = unsafe {
            veloce_cubism_copy_drawable_masks(self.handle, index, masks.as_mut_ptr(), mask_count)
        };

        if copied_masks != mask_count {
            bail!("Could not copy drawable masks");
        }

        let mut multiply_color = [0.0f32; 4];

        let copied_multiply = unsafe {
            veloce_cubism_copy_drawable_color(self.handle, index, 0, multiply_color.as_mut_ptr(), 4)
        };

        if copied_multiply != 4 {
            bail!("Could not read drawable multiply color");
        }

        let mut screen_color = [0.0f32; 4];

        let copied_screen = unsafe {
            veloce_cubism_copy_drawable_color(self.handle, index, 1, screen_color.as_mut_ptr(), 4)
        };

        if copied_screen != 4 {
            bail!("Could not read drawable screen color");
        }

        if multiply_color
            .iter()
            .chain(screen_color.iter())
            .any(|value| !value.is_finite())
        {
            bail!("Drawable color contains invalid values");
        }

        Ok(DrawableMetadata {
            id,
            texture_index,
            draw_order,
            blend_mode,
            parent_part_index,
            constant_flags,
            dynamic_flags,
            opacity,
            masks,
            multiply_color,
            screen_color,
        })
    }

    pub fn drawable(&self, drawable_index: usize) -> Result<Drawable> {
        let geometry = self.drawable_geometry(drawable_index)?;
        let metadata = self.drawable_metadata(drawable_index)?;

        Ok(Drawable {
            index: drawable_index,
            geometry,
            metadata,
        })
    }

    pub fn drawables(&self) -> Result<Vec<Drawable>> {
        let count = self.drawable_count()?;

        let mut drawables = Vec::with_capacity(count);

        for index in 0..count {
            drawables.push(self.drawable(index)?);
        }

        // Cubism Core provides the authoritative render rank
        // for each drawable. Lower ranks must be rendered first.
        let render_orders = self.render_orders()?;

        if render_orders.len() != count {
            bail!("Render order count does not match drawable count");
        }

        for (index, rank) in render_orders.iter().enumerate() {
            if *rank < 0 || (*rank as usize) >= count {
                bail!("Invalid render rank {rank} for drawable {index}");
            }
        }

        drawables.sort_by_key(|drawable| render_orders[drawable.index]);

        Ok(drawables)
    }

    pub fn refresh_drawables(&self, drawables: &mut [Drawable]) -> Result<()> {
        let drawable_count = self.drawable_count()?;
        if drawables.len() != drawable_count {
            bail!(
                "Drawable count changed from {} to {} during refresh",
                drawables.len(),
                drawable_count
            );
        }

        for drawable in drawables {
            if drawable.index >= drawable_count {
                bail!("Drawable index {} is out of range", drawable.index);
            }
            if drawable.geometry.positions.is_empty() {
                continue;
            }

            let index = c_int::try_from(drawable.index)
                .context("Drawable index exceeds native integer range")?;
            let float_capacity = drawable
                .geometry
                .positions
                .len()
                .checked_mul(2)
                .context("Drawable position buffer size overflow")?;
            let native_float_capacity = c_int::try_from(float_capacity)
                .context("Drawable position buffer exceeds native integer range")?;
            let mut dynamic_flags = 0;
            let mut opacity = 0.0;
            let mut multiply_color = [0.0; 4];
            let mut screen_color = [0.0; 4];

            let copied = unsafe {
                veloce_cubism_copy_drawable_frame(
                    self.handle,
                    index,
                    drawable.geometry.positions.as_mut_ptr().cast::<f32>(),
                    native_float_capacity,
                    &mut dynamic_flags,
                    &mut opacity,
                    multiply_color.as_mut_ptr(),
                    screen_color.as_mut_ptr(),
                )
            };

            if copied != native_float_capacity {
                bail!(
                    "Could not refresh drawable {} positions",
                    drawable.metadata.id
                );
            }

            drawable.metadata.dynamic_flags =
                u8::try_from(dynamic_flags).context("Invalid dynamic drawable flags")?;
            if !opacity.is_finite() {
                bail!("Drawable opacity is not finite");
            }
            drawable.metadata.opacity = opacity;

            if multiply_color
                .iter()
                .chain(screen_color.iter())
                .any(|value| !value.is_finite())
            {
                bail!("Drawable color contains invalid values");
            }
            drawable.metadata.multiply_color = multiply_color;
            drawable.metadata.screen_color = screen_color;
        }

        Ok(())
    }

    pub fn parameter_value(&self, parameter_index: usize) -> Result<f32> {
        let count = self.parameter_count()?;
        if parameter_index >= count {
            bail!("Parameter index {parameter_index} is out of range (count: {count})");
        }

        let index = c_int::try_from(parameter_index)
            .context("Parameter index exceeds native integer range")?;
        let value = unsafe { veloce_cubism_parameter_value(self.handle, index, 0) };
        if !value.is_finite() {
            bail!("Could not read Cubism parameter at index {parameter_index}");
        }

        Ok(value)
    }

    fn read_count(&self, count: c_int) -> Result<usize> {
        usize::try_from(count).map_err(|_| anyhow!("Invalid count returned by Cubism Core"))
    }
}

impl Drop for CubismModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                veloce_cubism_destroy(self.handle);
            }

            self.handle = std::ptr::null_mut();
        }
    }
}

// The native model is not assumed to be thread-safe.
