//! The picture a request starts from (`init_image`) and the region of it
//! that is painted again (`mask`): how many of the steps run, how the
//! picture is laid onto the size drawn, and which latents and pixels the
//! mask lets change. The arithmetic alone; the driver owns the pixels'
//! handles and the passes.

/// The strength of a request that names none.
pub const DEFAULT_STRENGTH: f32 = 0.6;

/// The steps of `steps` that run at `strength` (0 to 1): its last ones, one
/// at least, as many of them as the strength is of the whole.
#[must_use]
pub fn steps_run(steps: u32, strength: f32) -> u32 {
    ((steps as f32 * strength).round() as u32).clamp(1, steps.max(1))
}

/// The size drawn where a request names none: its picture's, shrunk under
/// `most` pixels where it is larger, each side cut to a whole `multiple`
/// (one at least).
#[must_use]
pub fn size_of((width, height): (u32, u32), most: u64, multiple: u32) -> (u32, u32) {
    let pixels = f64::from(width) * f64::from(height);
    let scale = (most as f64 / pixels).sqrt().min(1.0);
    let multiple = multiple.max(1);
    // (the root of a square is whole, but its product with a side may land
    // a hair short of it)
    let side = |v: u32| ((f64::from(v) * scale + 1e-6) as u32 / multiple).max(1) * multiple;
    (side(width), side(height))
}

/// How a picture covers another size: resampled to `resize`, then cut to
/// the window of that size at (`left`, `top`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cover {
    pub resize: (u32, u32),
    pub left: u32,
    pub top: u32,
}

/// How a `from` picture covers `to`: scaled, its shape kept, until neither
/// side is short, its middle kept.
#[must_use]
pub fn cover(from: (u32, u32), to: (u32, u32)) -> Cover {
    let (w, h) = (u64::from(from.0.max(1)), u64::from(from.1.max(1)));
    let (tw, th) = (u64::from(to.0), u64::from(to.1));
    let side = |of: u64, by: u64, over: u64| {
        u32::try_from((of * by + over / 2) / over).unwrap_or(u32::MAX)
    };
    // (the side that is scaled further is the one that fits exactly)
    let resize = if tw * h >= th * w {
        (to.0, side(h, tw, w).max(to.1))
    } else {
        (side(w, th, h).max(to.0), to.1)
    };
    Cover {
        resize,
        left: (resize.0 - to.0) / 2,
        top: (resize.1 - to.1) / 2,
    }
}

/// Refuses a mask that is no PNG, or holds transparency: OpenAI's masks are
/// painted by what is transparent and these by what is light, and one read
/// the other way would repaint what was to be kept.
pub fn mask_format(bytes: &[u8]) -> Result<(), String> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if !bytes.starts_with(SIGNATURE) {
        return Err("a `mask` is a PNG, white where the picture is painted again".into());
    }
    // The header's colour type: 0 grey, 2 RGB; 3 a palette, 4 and 6 with
    // an alpha.
    match bytes.get(25) {
        Some(0 | 2) => Ok(()),
        _ => Err(
            "a `mask` is a grey or RGB PNG with no transparency: white is painted again, black \
             is kept"
                .into(),
        ),
    }
}

/// The latents a mask lets change, row by row, 1 or 0: those any of whose
/// `cell` x `cell` pixels is not black. `mask` is RGB8, `width` pixels wide,
/// both its sides whole multiples of `cell`.
#[must_use]
pub fn repainted(mask: &[u8], width: u32, cell: u32) -> Vec<f32> {
    let (width, cell) = (width as usize, cell.max(1) as usize);
    let across = width / cell;
    let mut cells = vec![0.0; across * (mask.len() / 3 / width.max(1) / cell)];
    for (i, pixel) in mask.as_chunks::<3>().0.iter().enumerate() {
        if pixel.iter().any(|&v| v > 0)
            && let Some(at) = cells.get_mut(i / width / cell * across + i % width / cell)
        {
            *at = 1.0;
        }
    }
    cells
}

/// `drawn` laid over `start` through `mask`, all RGB8 of one size: the
/// start's own bytes where the mask is black, the drawn ones where it is
/// white, between them in between.
#[must_use]
pub fn over(start: &[u8], drawn: &[u8], mask: &[u8]) -> Vec<u8> {
    start
        .iter()
        .zip(drawn)
        .zip(mask)
        .map(|((&start, &drawn), &by)| {
            let by = u32::from(by);
            ((u32::from(start) * (255 - by) + u32::from(drawn) * by + 127) / 255) as u8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_strength_runs_its_share_of_the_steps_one_at_least() {
        assert_eq!(steps_run(28, 0.6), 17);
        assert_eq!(steps_run(28, 1.0), 28);
        assert_eq!(steps_run(28, 0.01), 1);
        assert_eq!(steps_run(1, 0.3), 1);
    }

    #[test]
    fn a_picture_naming_no_size_is_drawn_at_its_own_under_the_most() {
        let most = 1024 * 1024;
        assert_eq!(size_of((1024, 1024), most, 32), (1024, 1024));
        assert_eq!(size_of((640, 500), most, 32), (640, 480));
        assert_eq!(size_of((2048, 2048), most, 32), (1024, 1024));
        let (w, h) = size_of((4000, 3000), most, 32);
        assert!(w % 32 == 0 && h % 32 == 0 && u64::from(w * h) <= most);
        assert_eq!((w, h), (1152, 864));
        assert_eq!(size_of((5, 9), most, 32), (32, 32));
    }

    #[test]
    fn a_picture_covers_a_size_with_its_middle() {
        let at = |from, to| {
            let c = cover(from, to);
            (c.resize, c.left, c.top)
        };
        assert_eq!(at((512, 512), (512, 512)), ((512, 512), 0, 0));
        assert_eq!(at((512, 512), (1024, 1024)), ((1024, 1024), 0, 0));
        assert_eq!(at((2000, 1000), (512, 512)), ((1024, 512), 256, 0));
        assert_eq!(at((1000, 2000), (512, 512)), ((512, 1024), 0, 256));
        // never short of a side, whatever the shapes round to
        for from in [(1, 1), (3, 7), (1999, 1001), (833, 1217)] {
            for to in [(64, 4096), (832, 1216), (1216, 832), (1024, 1024)] {
                let c = cover(from, to);
                assert!(c.resize.0 >= to.0 && c.resize.1 >= to.1, "{from:?} {to:?}");
                assert!(c.left + to.0 <= c.resize.0 && c.top + to.1 <= c.resize.1);
            }
        }
    }

    #[test]
    fn a_mask_is_a_png_without_transparency() {
        let png = |colour: u8| {
            let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x08\0\0\0\x08\x08".to_vec();
            bytes.push(colour);
            bytes
        };
        for colour in [0, 2] {
            assert_eq!(mask_format(&png(colour)), Ok(()));
        }
        for colour in [3, 4, 6] {
            assert!(mask_format(&png(colour)).is_err(), "{colour}");
        }
        assert!(mask_format(b"\xff\xd8\xff").is_err());
        assert!(mask_format(b"").is_err());
    }

    #[test]
    fn a_latent_is_painted_again_where_any_of_its_pixels_is() {
        // 4x4 pixels, 2 a cell; one faint pixel in the cell right and below.
        let mut mask = vec![0u8; 4 * 4 * 3];
        mask[(3 * 4 + 2) * 3] = 1;
        assert_eq!(repainted(&mask, 4, 2), [0.0, 0.0, 0.0, 1.0]);
        mask[0] = 255;
        assert_eq!(repainted(&mask, 4, 2), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn what_a_mask_keeps_is_the_pictures_own_bytes() {
        let start: Vec<u8> = (0..=255).collect();
        let drawn: Vec<u8> = (0..=255).rev().collect();
        assert_eq!(over(&start, &drawn, &[0; 256]), start);
        assert_eq!(over(&start, &drawn, &[255; 256]), drawn);
        assert_eq!(over(&[0], &[200], &[128]), [100]);
    }
}
