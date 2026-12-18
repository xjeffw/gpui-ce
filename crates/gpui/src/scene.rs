// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla,
    Pixels, Point, Radians, ScaledFilter, ScaledPixels, Size, bounds_tree::BoundsTree, point,
};
use smallvec::SmallVec;
use std::{
    fmt::Debug,
    iter::Peekable,
    mem,
    ops::{Add, Range, Sub},
    slice,
    sync::Arc,
};

#[allow(non_camel_case_types, unused)]
#[expect(missing_docs)]
pub type PathVertex_ScaledPixels = PathVertex<ScaledPixels>;

#[expect(missing_docs)]
pub type DrawOrder = u32;

#[derive(Clone, Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree<ScaledPixels>,
    layer_stack: Vec<DrawOrder>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<Path<ScaledPixels>>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub backdrop_filters: Vec<BackdropFilter>,
    pub filter_boundaries: Vec<FilterBoundary>,
    pub offscreen_surfaces: Vec<OffscreenSurface>,
    /// The sprites whose look follows the clock, which [`Scene::animate`] updates.
    pub(crate) animated_sprites: Vec<AnimatedSprite>,
    /// How many of `offscreen_surfaces` have an opacity animation.
    animated_surfaces: usize,
    /// Offscreen surfaces whose textures a renderer keeps though no scene in this one paints
    /// them: those that a surface composited from its texture was rendered with, which a later
    /// render of that surface composites again (`Scene::retain_nested_offscreen_surfaces`).
    retained_offscreen_surfaces: Vec<OffscreenSurfaceId>,
}

/// How an animated sprite looks at one moment: its colour, before the opacity of the element
/// that painted it, and its transformation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpriteAppearance {
    /// The sprite's colour.
    pub color: Hsla,
    /// The sprite's transformation, in the window's device pixels.
    pub transformation: TransformationMatrix,
}

/// What an animated sprite looks like at any moment, as [`crate::Window::paint_animated_svg`]
/// paints it: the window applies it each time it presents a frame, so that a sprite that only
/// turns or changes colour needs no frame to be drawn.
#[derive(Clone)]
pub struct SpriteAnimation(Arc<dyn Fn(std::time::Instant) -> SpriteAppearance + Send + Sync>);

impl SpriteAnimation {
    /// An animation that gives the sprite the look `appearance` returns for a moment.
    pub fn new(
        appearance: impl Fn(std::time::Instant) -> SpriteAppearance + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(appearance))
    }

    /// How the sprite looks at `now`.
    pub fn appearance(&self, now: std::time::Instant) -> SpriteAppearance {
        (self.0)(now)
    }
}

impl Debug for SpriteAnimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpriteAnimation")
    }
}

/// The colour of a glyph at any moment, as [`crate::Window::with_color_animations`] paints it:
/// the window applies it each time it presents a frame, so that text whose colours cycle needs
/// no frame to be drawn.
#[derive(Clone)]
pub struct ColorAnimation(Arc<dyn Fn(std::time::Instant) -> ColorFrame + Send + Sync>);

/// The colour of an animated glyph at one moment, as a [`ColorAnimation`] gives it, and when that
/// colour next changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorFrame {
    /// The glyph's colour.
    pub color: Hsla,
    /// When the colour next changes, or `None` when it keeps this one from now on.
    pub next_change: Option<std::time::Instant>,
}

impl ColorAnimation {
    /// An animation that gives the glyph the colour `color` returns for a moment, which changes
    /// continuously: the window presents every frame for it.
    pub fn new(color: impl Fn(std::time::Instant) -> Hsla + Send + Sync + 'static) -> Self {
        Self(Arc::new(move |now| ColorFrame {
            color: color(now),
            next_change: Some(now),
        }))
    }

    /// An animation that gives the glyph the colour `frame` returns for a moment, which also
    /// says when that colour next changes: the window presents frames for it only then.
    pub fn paced(frame: impl Fn(std::time::Instant) -> ColorFrame + Send + Sync + 'static) -> Self {
        Self(Arc::new(frame))
    }

    /// The glyph's colour at `now`.
    pub fn color(&self, now: std::time::Instant) -> Hsla {
        (self.0)(now).color
    }

    /// The glyph's colour at `now`, and when it next changes.
    pub fn frame(&self, now: std::time::Instant) -> ColorFrame {
        (self.0)(now)
    }
}

impl Debug for ColorAnimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ColorAnimation")
    }
}

/// The opacity of an offscreen surface at one moment, as an [`OpacityAnimation`] gives it, and
/// when that opacity next changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpacityFrame {
    /// The opacity the surface is composited at.
    pub opacity: f32,
    /// When the opacity next changes, or `None` when it keeps this one from now on.
    pub next_change: Option<std::time::Instant>,
}

/// The opacity of an offscreen surface at any moment, as [`crate::Window::paint_offscreen_animated`]
/// paints it: the window applies it each time it presents a frame, and presents frames only
/// when it changes, so that a surface that only fades in and out, as a blinking cursor does,
/// needs no frame to be drawn.
#[derive(Clone)]
pub struct OpacityAnimation(Arc<dyn Fn(std::time::Instant) -> OpacityFrame + Send + Sync>);

impl OpacityAnimation {
    /// An animation that gives the surface the opacity `frame` returns for a moment.
    pub fn new(frame: impl Fn(std::time::Instant) -> OpacityFrame + Send + Sync + 'static) -> Self {
        Self(Arc::new(frame))
    }

    /// The surface's opacity at `now`, and when it next changes.
    pub fn frame(&self, now: std::time::Instant) -> OpacityFrame {
        (self.0)(now)
    }
}

impl Debug for OpacityAnimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OpacityAnimation")
    }
}

/// What makes a sprite of the scene change as frames are presented.
#[derive(Clone, Debug)]
pub(crate) enum SpriteMotion {
    /// Its colour and its transformation.
    Appearance(SpriteAnimation),
    /// Its colour alone.
    Color(ColorAnimation),
}

impl SpriteMotion {
    fn key(&self) -> *const () {
        match self {
            SpriteMotion::Appearance(animation) => Arc::as_ptr(&animation.0) as *const (),
            SpriteMotion::Color(animation) => Arc::as_ptr(&animation.0) as *const (),
        }
    }

    /// The look at `now`, and when it next changes.
    fn at(
        &self,
        now: std::time::Instant,
    ) -> (
        Hsla,
        Option<TransformationMatrix>,
        Option<std::time::Instant>,
    ) {
        match self {
            SpriteMotion::Appearance(animation) => {
                let appearance = animation.appearance(now);
                (appearance.color, Some(appearance.transformation), Some(now))
            }
            SpriteMotion::Color(animation) => {
                let frame = animation.frame(now);
                (frame.color, None, frame.next_change)
            }
        }
    }
}

/// The list of sprites an animated sprite is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnimatedSpriteKind {
    Monochrome,
    Subpixel,
}

/// A sprite of the scene that animates, with the opacity its colour is painted at.
#[derive(Clone, Debug)]
pub(crate) struct AnimatedSprite {
    kind: AnimatedSpriteKind,
    index: usize,
    opacity: f32,
    animation: SpriteMotion,
}

/// Sorts `sprites` by `key`, moving the indices of the animated sprites of `kind` along.
fn sort_sprites<T: Copy, K: Ord>(
    sprites: &mut Vec<T>,
    key: impl Fn(&T) -> K,
    animated: &mut [AnimatedSprite],
    kind: AnimatedSpriteKind,
) {
    if !animated.iter().any(|sprite| sprite.kind == kind) {
        sprites.sort_by_key(key);
        return;
    }
    let mut sorted: Vec<usize> = (0..sprites.len()).collect();
    sorted.sort_by_key(|&index| key(&sprites[index]));
    let mut moved_to = vec![0; sorted.len()];
    for (to, &from) in sorted.iter().enumerate() {
        moved_to[from] = to;
    }
    *sprites = sorted.iter().map(|&index| sprites[index]).collect();
    for sprite in animated.iter_mut().filter(|sprite| sprite.kind == kind) {
        sprite.index = moved_to[sprite.index];
    }
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.backdrop_filters.clear();
        self.filter_boundaries.clear();
        self.offscreen_surfaces.clear();
        self.animated_sprites.clear();
        self.animated_surfaces = 0;
        self.retained_offscreen_surfaces.clear();
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self, bounds: Bounds<ScaledPixels>) {
        let order = self.primitive_bounds.insert(bounds);
        self.layer_stack.push(order);
        self.paint_operations
            .push(PaintOperation::StartLayer(bounds));
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    /// Raise the draw-order floor so every primitive inserted afterwards sorts above everything
    /// inserted before. Called before painting deferred draws so overlays (tooltips, popovers,
    /// drag images) sort above the main scene — and a deferred backdrop's order can't fall inside
    /// a content-filter (`filter`) order range left behind by the main scene.
    pub fn raise_order_floor(&mut self) {
        let floor = self.primitive_bounds.max_order() + 1;
        self.primitive_bounds.set_order_floor(floor);
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        let mut primitive = primitive.into();
        let clipped_bounds = primitive
            .bounds()
            .intersect(&primitive.content_mask().bounds);

        // Content-filter boundaries must always be inserted as matched pairs — dropping one
        // (e.g. for an empty clipped region) would orphan its partner and corrupt the renderer's
        // target stack. Each marker takes an order strictly above ALL prior content, so the start
        // sorts after everything painted before it and the element's own children (which overlap
        // the marker bounds) sort strictly above the start. This keeps a marker's order range from
        // colliding with unrelated non-overlapping content that reuses low orderings (e.g. a
        // background grid), which would otherwise sweep that content into the group. Content
        // painted *after* the group is held above it by raising the order floor when the end
        // marker is inserted (see below) — otherwise a later non-overlapping sibling could reuse a
        // low order that lands inside the start..end range and be swept into the group.
        let is_filter_boundary = matches!(primitive, Primitive::FilterBoundary(_));

        if clipped_bounds.is_empty() && !is_filter_boundary {
            return;
        }

        // A surface whose opacity animates sorts above everything painted before it, so that
        // the frames presented for its animation can composite all of that from one texture
        // (`Scene::cache_below_animations`).
        let is_animated_surface = matches!(
            &primitive,
            Primitive::OffscreenSurface(surface) if surface.opacity_animation.is_some()
        );
        let order = if is_animated_surface && self.layer_stack.is_empty() {
            self.primitive_bounds.insert_above_all(clipped_bounds)
        } else if is_filter_boundary {
            let order_bounds = if clipped_bounds.is_empty() {
                *primitive.bounds()
            } else {
                clipped_bounds
            };
            self.primitive_bounds.insert_above_all(order_bounds)
        } else {
            self.layer_stack
                .last()
                .copied()
                .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds))
        };
        match &mut primitive {
            Primitive::Shadow(shadow) => {
                shadow.order = order;
                self.shadows.push(*shadow);
            }
            Primitive::Quad(quad) => {
                quad.order = order;
                self.quads.push(*quad);
            }
            Primitive::Path(path) => {
                path.order = order;
                path.id = PathId(self.paths.len());
                self.paths.push(path.clone());
            }
            Primitive::Underline(underline) => {
                underline.order = order;
                self.underlines.push(*underline);
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.order = order;
                self.monochrome_sprites.push(*sprite);
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.order = order;
                self.subpixel_sprites.push(*sprite);
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.order = order;
                self.polychrome_sprites.push(*sprite);
            }
            Primitive::Surface(surface) => {
                surface.order = order;
                self.surfaces.push(surface.clone());
            }
            Primitive::BackdropFilter(filter) => {
                filter.order = order;
                self.backdrop_filters.push(filter.clone());
            }
            Primitive::FilterBoundary(boundary) => {
                boundary.order = order;
                if !boundary.is_start {
                    // A closed content-filter group is a draw-order barrier: everything painted
                    // afterwards must sort above the group's end marker so it can't fall back
                    // inside the group's order range (subsequent non-overlapping content otherwise
                    // reuses a low order). Mirrors the floor raised before deferred draws in
                    // `raise_order_floor`.
                    self.primitive_bounds.set_order_floor(order + 1);
                }
                self.filter_boundaries.push(boundary.clone());
            }
            Primitive::OffscreenSurface(surface) => {
                surface.order = order;
                if surface.opacity_animation.is_some() {
                    self.animated_surfaces += 1;
                }
                self.offscreen_surfaces.push(surface.clone());
            }
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
    }

    /// Makes the sprite inserted last, at `index` of the sprites of `kind`, follow `animation`,
    /// at `opacity`.
    pub(crate) fn animate_sprite(
        &mut self,
        kind: AnimatedSpriteKind,
        index: usize,
        opacity: f32,
        animation: SpriteMotion,
    ) {
        self.paint_operations.push(PaintOperation::AnimateSprite {
            kind,
            opacity,
            animation: animation.clone(),
        });
        self.animated_sprites.push(AnimatedSprite {
            kind,
            index,
            opacity,
            animation,
        });
    }

    /// Whether the scene holds sprites or offscreen surfaces whose look follows the clock.
    pub fn is_animated(&self) -> bool {
        !self.animated_sprites.is_empty() || self.animated_surfaces > 0
    }

    /// Gives each animated sprite the look its animation has at `now`, and each animated
    /// offscreen surface its opacity. Sprites that share an animation compute it once.
    ///
    /// Returns when the scene next looks different: the earliest moment at which an animation
    /// changes next (`now` for one that changes continuously), or `None` when nothing in it
    /// changes again.
    pub fn animate(&mut self, now: std::time::Instant) -> Option<std::time::Instant> {
        let mut next_change = self.animate_sprites(now);
        if self.animated_surfaces > 0 {
            for surface in &mut self.offscreen_surfaces {
                let Some(animation) = &surface.opacity_animation else {
                    continue;
                };
                let frame = animation.frame(now);
                surface.opacity = frame.opacity.clamp(0.0, 1.0);
                next_change = match (next_change, frame.next_change) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
        }
        next_change
    }

    /// Gives each animated sprite its look at `now`, and returns when the first of them next
    /// changes.
    fn animate_sprites(&mut self, now: std::time::Instant) -> Option<std::time::Instant> {
        let mut next_change: Option<std::time::Instant> = None;
        let mut last: Option<(
            *const (),
            (
                Hsla,
                Option<TransformationMatrix>,
                Option<std::time::Instant>,
            ),
        )> = None;
        for animated in &self.animated_sprites {
            let key = animated.animation.key();
            let (color, transformation, changes) = match last {
                Some((last_key, look)) if last_key == key => look,
                _ => {
                    let look = animated.animation.at(now);
                    last = Some((key, look));
                    look
                }
            };
            if let Some(changes) = changes {
                next_change = Some(next_change.map_or(changes, |next| next.min(changes)));
            }
            let color = color.opacity(animated.opacity);
            let (sprite_color, sprite_transformation) = match animated.kind {
                AnimatedSpriteKind::Monochrome => {
                    let Some(sprite) = self.monochrome_sprites.get_mut(animated.index) else {
                        continue;
                    };
                    (&mut sprite.color, &mut sprite.transformation)
                }
                AnimatedSpriteKind::Subpixel => {
                    let Some(sprite) = self.subpixel_sprites.get_mut(animated.index) else {
                        continue;
                    };
                    (&mut sprite.color, &mut sprite.transformation)
                }
            };
            *sprite_color = color;
            if let Some(transformation) = transformation {
                *sprite_transformation = transformation;
            }
        }
        next_change
    }

    /// Leaves out the scenes of the offscreen surfaces that a presented frame rendered, whose
    /// textures now hold them, so that presenting the frame again renders none of them.
    pub(crate) fn forget_presented_offscreen_scenes(&mut self) {
        let mut retained = mem::take(&mut self.retained_offscreen_surfaces);
        for surface in &mut self.offscreen_surfaces {
            if let Some(scene) = surface.scene.take() {
                scene.for_each_live_offscreen_surface(&mut |id| retained.push(id));
            }
        }
        self.retained_offscreen_surfaces = retained;
    }

    /// Moves everything that the frames presented again for the scene's animations draw alike
    /// into an offscreen surface with the id `id`, of the size of the window, `size`, so that
    /// those frames composite all of it from one texture, rendered once, instead of rendering it
    /// again. What stays above the texture is the animated sprites and surfaces, and what is drawn
    /// after them where they or what stays with them could change it: everything else draws
    /// first, in its own order, and what a frame presents stays the same.
    ///
    /// The scene's paint operations, which a later frame replays, stay as they are. Returns
    /// whether anything moved: nothing does when no animation is above any primitive, or when a
    /// content-filter group ends above the lowest animation.
    pub(crate) fn cache_below_animations(
        &mut self,
        id: OffscreenSurfaceId,
        size: Size<DevicePixels>,
    ) -> bool {
        let animated_monochrome: Vec<usize> = self
            .animated_sprites
            .iter()
            .filter(|animated| animated.kind == AnimatedSpriteKind::Monochrome)
            .map(|animated| animated.index)
            .collect();
        let animated_subpixel: Vec<usize> = self
            .animated_sprites
            .iter()
            .filter(|animated| animated.kind == AnimatedSpriteKind::Subpixel)
            .map(|animated| animated.index)
            .collect();
        let sprite_orders = animated_monochrome
            .iter()
            .filter_map(|index| {
                self.monochrome_sprites
                    .get(*index)
                    .map(|sprite| sprite.order)
            })
            .chain(
                animated_subpixel
                    .iter()
                    .filter_map(|index| self.subpixel_sprites.get(*index).map(|s| s.order)),
            );
        let surface_orders = self
            .offscreen_surfaces
            .iter()
            .filter(|surface| surface.opacity_animation.is_some())
            .map(|surface| surface.order);
        let Some(boundary) = sprite_orders.chain(surface_orders).min() else {
            return false;
        };
        // A group renders what it holds apart, so it would have to move whole.
        if self
            .filter_boundaries
            .last()
            .is_some_and(|last| last.order >= boundary)
        {
            return false;
        }

        // The primitives from the lowest animation up, in the order a frame draws them, each with
        // the region whose pixels it changes or reads.
        type Region = SmallVec<[Bounds<ScaledPixels>; 4]>;
        let mut above: Vec<(DrawOrder, PrimitiveKind, usize, Region, bool)> = Vec::new();
        fn one(bounds: Bounds<ScaledPixels>) -> Region {
            smallvec::smallvec![bounds]
        }
        fn clipped(
            bounds: Bounds<ScaledPixels>,
            mask: &ContentMask<ScaledPixels>,
        ) -> Bounds<ScaledPixels> {
            bounds.intersect(&mask.bounds)
        }
        fn blur_reach(filters: &[ScaledFilter]) -> ScaledPixels {
            let radius: f32 = filters
                .iter()
                .map(|filter| match filter {
                    ScaledFilter::Blur(radius) => radius.0,
                    _ => 0.,
                })
                .sum();
            ScaledPixels(radius * 3. + 2.)
        }
        // A quad without a background paints its border alone, which leaves its middle to what
        // is around it: a window's border is drawn around all of the window.
        fn quad_region(quad: &Quad) -> Region {
            let full = || one(clipped(quad.bounds, &quad.content_mask));
            if !quad.background.is_transparent() {
                return full();
            }
            let (widths, radii, bounds) = (quad.border_widths, quad.corner_radii, quad.bounds);
            if quad.border_color.is_transparent()
                || [widths.top, widths.right, widths.bottom, widths.left]
                    .iter()
                    .all(|width| width.0 <= 0.)
            {
                return Region::new();
            }
            let top = widths.top.0.max(radii.top_left.0).max(radii.top_right.0);
            let bottom = widths
                .bottom
                .0
                .max(radii.bottom_left.0)
                .max(radii.bottom_right.0);
            let left = widths.left.0.max(radii.top_left.0).max(radii.bottom_left.0);
            let right = widths
                .right
                .0
                .max(radii.top_right.0)
                .max(radii.bottom_right.0);
            let (x, y) = (bounds.origin.x.0, bounds.origin.y.0);
            let (width, height) = (bounds.size.width.0, bounds.size.height.0);
            if top + bottom >= height || left + right >= width {
                return full();
            }
            let rect = |x: f32, y: f32, width: f32, height: f32| Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: Size {
                    width: ScaledPixels(width),
                    height: ScaledPixels(height),
                },
            };
            [
                rect(x, y, width, top),
                rect(x, y + height - bottom, width, bottom),
                rect(x, y + top, left, height - top - bottom),
                rect(x + width - right, y + top, right, height - top - bottom),
            ]
            .into_iter()
            .map(|strip| clipped(strip, &quad.content_mask))
            .filter(|strip| !strip.is_empty())
            .collect()
        }
        macro_rules! collect_above {
            ($items:expr, $kind:expr, |$item:ident, $index:ident| $region:expr, $animated:expr) => {
                let start = $items.partition_point(|item| item.order < boundary);
                for ($index, $item) in $items.iter().enumerate().skip(start) {
                    above.push(($item.order, $kind, $index, $region, $animated));
                }
            };
        }
        collect_above!(
            self.shadows,
            PrimitiveKind::Shadow,
            |shadow, _index| one(clipped(
                shadow
                    .bounds
                    .dilate(ScaledPixels(shadow.blur_radius.0 * 3. + 2.)),
                &shadow.content_mask
            )),
            false
        );
        collect_above!(
            self.quads,
            PrimitiveKind::Quad,
            |quad, _index| quad_region(quad),
            false
        );
        collect_above!(
            self.paths,
            PrimitiveKind::Path,
            |path, _index| one(clipped(path.bounds, &path.content_mask)),
            false
        );
        collect_above!(
            self.underlines,
            PrimitiveKind::Underline,
            |underline, _index| one(clipped(underline.bounds, &underline.content_mask)),
            false
        );
        collect_above!(
            self.monochrome_sprites,
            PrimitiveKind::MonochromeSprite,
            |sprite, index| one(clipped(sprite.bounds, &sprite.content_mask)),
            animated_monochrome.contains(&index)
        );
        collect_above!(
            self.subpixel_sprites,
            PrimitiveKind::SubpixelSprite,
            |sprite, index| one(clipped(sprite.bounds, &sprite.content_mask)),
            animated_subpixel.contains(&index)
        );
        collect_above!(
            self.polychrome_sprites,
            PrimitiveKind::PolychromeSprite,
            |sprite, _index| one(clipped(sprite.bounds, &sprite.content_mask)),
            false
        );
        collect_above!(
            self.surfaces,
            PrimitiveKind::Surface,
            |surface, _index| one(clipped(surface.bounds, &surface.content_mask)),
            false
        );
        collect_above!(
            self.offscreen_surfaces,
            PrimitiveKind::OffscreenSurface,
            |surface, _index| one(clipped(surface.bounds, &surface.content_mask)),
            surface.opacity_animation.is_some()
        );
        // A backdrop filter reads around the region it blurs.
        collect_above!(
            self.backdrop_filters,
            PrimitiveKind::BackdropFilter,
            |filter, _index| one(filter.bounds.dilate(blur_reach(&filter.filters))),
            false
        );
        above.sort_by_key(|(order, kind, index, _, _)| (*order, *kind, *index));

        // What stays above the texture: the animations, and what a frame draws after something
        // that stays, in a region that overlaps its own, whose pixels the animations change.
        let mut kept_regions: Vec<Bounds<ScaledPixels>> = Vec::new();
        let mut stays = std::collections::HashSet::new();
        for (_, kind, index, region, animated) in &above {
            let overlaps = || {
                region
                    .iter()
                    .any(|rect| kept_regions.iter().any(|kept| kept.intersects(rect)))
            };
            if *animated || overlaps() {
                kept_regions.extend(region.iter().copied());
                stays.insert((*kind, *index));
            }
        }
        let total = self.shadows.len()
            + self.quads.len()
            + self.paths.len()
            + self.underlines.len()
            + self.monochrome_sprites.len()
            + self.subpixel_sprites.len()
            + self.polychrome_sprites.len()
            + self.surfaces.len()
            + self.backdrop_filters.len()
            + self.filter_boundaries.len()
            + self.offscreen_surfaces.len();
        if total == stays.len() {
            return false;
        }

        fn split<T>(
            items: &mut Vec<T>,
            kind: PrimitiveKind,
            stays: &std::collections::HashSet<(PrimitiveKind, usize)>,
        ) -> Vec<T> {
            let mut moved = Vec::new();
            let mut kept = Vec::new();
            for (index, item) in mem::take(items).into_iter().enumerate() {
                if stays.contains(&(kind, index)) {
                    kept.push(item);
                } else {
                    moved.push(item);
                }
            }
            *items = kept;
            moved
        }
        // An animated sprite's index among those of its kind that stay.
        let kept_before = |kind: PrimitiveKind, index: usize| {
            stays
                .iter()
                .filter(|(stay_kind, stay_index)| *stay_kind == kind && *stay_index < index)
                .count()
        };
        for animated in &mut self.animated_sprites {
            animated.index = match animated.kind {
                AnimatedSpriteKind::Monochrome => {
                    kept_before(PrimitiveKind::MonochromeSprite, animated.index)
                }
                AnimatedSpriteKind::Subpixel => {
                    kept_before(PrimitiveKind::SubpixelSprite, animated.index)
                }
            };
        }
        let mut cached = Scene {
            shadows: split(&mut self.shadows, PrimitiveKind::Shadow, &stays),
            quads: split(&mut self.quads, PrimitiveKind::Quad, &stays),
            paths: split(&mut self.paths, PrimitiveKind::Path, &stays),
            underlines: split(&mut self.underlines, PrimitiveKind::Underline, &stays),
            monochrome_sprites: split(
                &mut self.monochrome_sprites,
                PrimitiveKind::MonochromeSprite,
                &stays,
            ),
            subpixel_sprites: split(
                &mut self.subpixel_sprites,
                PrimitiveKind::SubpixelSprite,
                &stays,
            ),
            polychrome_sprites: split(
                &mut self.polychrome_sprites,
                PrimitiveKind::PolychromeSprite,
                &stays,
            ),
            surfaces: split(&mut self.surfaces, PrimitiveKind::Surface, &stays),
            backdrop_filters: split(
                &mut self.backdrop_filters,
                PrimitiveKind::BackdropFilter,
                &stays,
            ),
            filter_boundaries: mem::take(&mut self.filter_boundaries),
            offscreen_surfaces: split(
                &mut self.offscreen_surfaces,
                PrimitiveKind::OffscreenSurface,
                &stays,
            ),
            ..Scene::default()
        };
        cached.retained_offscreen_surfaces = mem::take(&mut self.retained_offscreen_surfaces);
        let bounds = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: Size {
                width: ScaledPixels(size.width.0 as f32),
                height: ScaledPixels(size.height.0 as f32),
            },
        };
        self.offscreen_surfaces.insert(
            0,
            OffscreenSurface {
                order: boundary - 1,
                id,
                bounds,
                content_mask: ContentMask { bounds },
                size,
                opacity: 1.0,
                scene: Some(Arc::new(cached)),
                opacity_animation: None,
            },
        );
        true
    }

    /// Keeps the textures of the offscreen surfaces that `scene` paints, and of those its own
    /// surfaces paint, while this scene composites a surface rendered from `scene` without it.
    ///
    /// A renderer frees the texture of every offscreen surface that a frame omits, and a surface
    /// composited from its texture, with no scene, omits those that it was rendered with. Their
    /// painters still hold them as painted, so that when the outer surface renders again with
    /// them unchanged, they are composited from their textures, which must still be there.
    pub(crate) fn retain_nested_offscreen_surfaces(&mut self, scene: &Scene) {
        let mut retained = mem::take(&mut self.retained_offscreen_surfaces);
        scene.for_each_live_offscreen_surface(&mut |id| retained.push(id));
        self.retained_offscreen_surfaces = retained;
    }

    /// Calls `f` with the id of each offscreen surface whose texture a renderer keeps for this
    /// scene: those it and its surfaces' scenes paint, and those they retain. A renderer frees the
    /// textures of the others.
    pub fn for_each_live_offscreen_surface(&self, f: &mut impl FnMut(OffscreenSurfaceId)) {
        for id in &self.retained_offscreen_surfaces {
            f(*id);
        }
        for surface in &self.offscreen_surfaces {
            f(surface.id);
            if let Some(scene) = surface.scene.as_deref() {
                scene.for_each_live_offscreen_surface(f);
            }
        }
    }

    /// The offscreen surface that is all the scene holds, if it holds one and nothing else.
    pub(crate) fn sole_offscreen_surface(&self) -> Option<&OffscreenSurface> {
        (self.paint_operations.len() == 1 && self.offscreen_surfaces.len() == 1)
            .then(|| &self.offscreen_surfaces[0])
    }

    /// Whether this scene, what a background layer holds, paints what `rendered` painted when the
    /// layer's texture was rendered from it: the same quads and the same offscreen surfaces, none
    /// of which this scene repaints. A layer holds only quads and offscreen surfaces, so anything
    /// else counts as a difference.
    pub(crate) fn paints_as_rendered(&self, rendered: &Scene) -> bool {
        self.paint_operations.len() == rendered.paint_operations.len()
            && self
                .paint_operations
                .iter()
                .zip(&rendered.paint_operations)
                .all(|operations| match operations {
                    (
                        PaintOperation::Primitive(Primitive::Quad(quad)),
                        PaintOperation::Primitive(Primitive::Quad(rendered)),
                    ) => quad == rendered,
                    (
                        PaintOperation::Primitive(Primitive::OffscreenSurface(surface)),
                        PaintOperation::Primitive(Primitive::OffscreenSurface(rendered)),
                    ) => {
                        surface.scene.is_none()
                            && surface.order == rendered.order
                            && surface.id == rendered.id
                            && surface.bounds == rendered.bounds
                            && surface.content_mask == rendered.content_mask
                            && surface.size == rendered.size
                            && surface.opacity == rendered.opacity
                    }
                    (PaintOperation::StartLayer(bounds), PaintOperation::StartLayer(rendered)) => {
                        bounds == rendered
                    }
                    (PaintOperation::EndLayer, PaintOperation::EndLayer) => true,
                    _ => false,
                })
    }

    /// Replaces the offscreen surface at `index` with `surface`, which takes the draw order of the
    /// one it replaces, in the scene's paint operations as well.
    pub(crate) fn replace_offscreen_surface(&mut self, index: usize, surface: OffscreenSurface) {
        let Some(current) = self.offscreen_surfaces.get_mut(index) else {
            return;
        };
        let replaced = OffscreenSurface {
            order: current.order,
            ..surface
        };
        let (current_id, current_size) = (current.id, current.size);
        *current = replaced.clone();
        if let Some(operation) = self.paint_operations.iter_mut().rev().find(|operation| {
            matches!(
                operation,
                PaintOperation::Primitive(Primitive::OffscreenSurface(previous))
                    if previous.id == current_id && previous.size == current_size
            )
        }) {
            *operation = PaintOperation::Primitive(Primitive::OffscreenSurface(replaced));
        }
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        // The animation of a sprite follows it, and goes with it when it is clipped away.
        let mut last_sprite = None;
        for operation in &prev_scene.paint_operations[range] {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    let (monochrome, subpixel) =
                        (self.monochrome_sprites.len(), self.subpixel_sprites.len());
                    self.insert_primitive(primitive.clone());
                    last_sprite = match primitive {
                        Primitive::MonochromeSprite(_)
                            if self.monochrome_sprites.len() > monochrome =>
                        {
                            Some((AnimatedSpriteKind::Monochrome, monochrome))
                        }
                        Primitive::SubpixelSprite(_) if self.subpixel_sprites.len() > subpixel => {
                            Some((AnimatedSpriteKind::Subpixel, subpixel))
                        }
                        _ => None,
                    };
                }
                PaintOperation::StartLayer(bounds) => self.push_layer(*bounds),
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::AnimateSprite {
                    kind,
                    opacity,
                    animation,
                } => {
                    if let Some((last_kind, index)) = last_sprite.take()
                        && last_kind == *kind
                    {
                        self.animate_sprite(*kind, index, *opacity, animation.clone());
                    }
                }
            }
        }
    }

    pub fn finish(&mut self) {
        self.shadows.sort_by_key(|shadow| shadow.order);
        self.quads.sort_by_key(|quad| quad.order);
        self.paths.sort_by_key(|path| path.order);
        self.underlines.sort_by_key(|underline| underline.order);
        sort_sprites(
            &mut self.monochrome_sprites,
            |sprite| (sprite.order, sprite.tile.tile_id),
            &mut self.animated_sprites,
            AnimatedSpriteKind::Monochrome,
        );
        sort_sprites(
            &mut self.subpixel_sprites,
            |sprite| (sprite.order, sprite.tile.tile_id),
            &mut self.animated_sprites,
            AnimatedSpriteKind::Subpixel,
        );
        self.polychrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.tile_id));
        self.surfaces.sort_by_key(|surface| surface.order);
        self.backdrop_filters.sort_by_key(|filter| filter.order);
        // Markers normally get distinct, monotonically-increasing orders (children overlap
        // their group bounds and so sort strictly between the start and end). The `!is_start`
        // tiebreak only matters for a degenerate empty group whose start and end tie: it keeps
        // the start (false = 0) ahead of the end (true = 1) so the pair stays well-formed.
        self.filter_boundaries
            .sort_by_key(|boundary| (boundary.order, !boundary.is_start));
        self.offscreen_surfaces.sort_by_key(|surface| surface.order);
    }

    /// Carries captured offscreen scenes forward from a frame that was never presented.
    ///
    /// [`crate::Window::paint_offscreen`] captures a surface's scene only when its caller reports the
    /// surface dirty; callers then treat that capture as painted and give later frames
    /// `scene: None` so the renderer composites its cached texture. If the frame holding the
    /// capture is replaced before the renderer sees it (a draw that refreshes the dispatch
    /// tree ahead of a key event, or a frame the renderer declined), that texture was never
    /// updated. Filling this frame's `None` entries from the unpresented frame keeps the
    /// capture alive until a frame actually presents it.
    pub(crate) fn inherit_offscreen_scenes(&mut self, unpresented: &Scene) {
        for surface in &mut self.offscreen_surfaces {
            let Some(previous) = unpresented
                .offscreen_surfaces
                .iter()
                .find(|previous| previous.id == surface.id)
            else {
                continue;
            };
            match (&mut surface.scene, &previous.scene) {
                (None, Some(scene)) if previous.size == surface.size => {
                    surface.scene = Some(Arc::clone(scene));
                }
                (Some(scene), Some(previous_scene)) => {
                    // Fresh captures are shared with paint_operations too, so get_mut would
                    // skip their nested surfaces. A replay of the same capture already has
                    // everything it needs; otherwise preserve the old scene via copy-on-write.
                    if !scene.offscreen_surfaces.is_empty() && !Arc::ptr_eq(scene, previous_scene) {
                        Arc::make_mut(scene).inherit_offscreen_scenes(previous_scene);
                    }
                }
                _ => {}
            }
        }

        // Cached elements replay paint_operations rather than the renderer's sorted arrays.
        // Keep both representations current so a later replay cannot lose these captures.
        for operation in &mut self.paint_operations {
            if let PaintOperation::Primitive(Primitive::OffscreenSurface(surface)) = operation
                && let Some(updated) = self
                    .offscreen_surfaces
                    .iter()
                    .find(|updated| updated.id == surface.id && updated.size == surface.size)
            {
                surface.scene = updated.scene.clone();
            }
        }
    }

    pub fn translate(&mut self, delta: Point<ScaledPixels>) {
        for operation in &mut self.paint_operations {
            match operation {
                PaintOperation::Primitive(primitive) => primitive.translate(delta),
                PaintOperation::StartLayer(bounds) => *bounds = *bounds + delta,
                PaintOperation::EndLayer | PaintOperation::AnimateSprite { .. } => {}
            }
        }

        for shadow in &mut self.shadows {
            shadow.bounds = shadow.bounds + delta;
            shadow.content_mask.bounds = shadow.content_mask.bounds + delta;
        }
        for quad in &mut self.quads {
            quad.bounds = quad.bounds + delta;
            quad.content_mask.bounds = quad.content_mask.bounds + delta;
        }
        for path in &mut self.paths {
            path.translate(delta);
        }
        for underline in &mut self.underlines {
            underline.bounds = underline.bounds + delta;
            underline.content_mask.bounds = underline.content_mask.bounds + delta;
        }
        for sprite in &mut self.monochrome_sprites {
            sprite.bounds = sprite.bounds + delta;
            sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
        }
        for sprite in &mut self.subpixel_sprites {
            sprite.bounds = sprite.bounds + delta;
            sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
        }
        for sprite in &mut self.polychrome_sprites {
            sprite.bounds = sprite.bounds + delta;
            sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
        }
        for surface in &mut self.surfaces {
            surface.bounds = surface.bounds + delta;
            surface.content_mask.bounds = surface.content_mask.bounds + delta;
        }
        for surface in &mut self.offscreen_surfaces {
            surface.bounds = surface.bounds + delta;
            surface.content_mask.bounds = surface.content_mask.bounds + delta;
        }
        for filter in &mut self.backdrop_filters {
            filter.bounds = filter.bounds + delta;
            filter.content_mask.bounds = filter.content_mask.bounds + delta;
        }
        for boundary in &mut self.filter_boundaries {
            boundary.bounds = boundary.bounds + delta;
            boundary.content_mask.bounds = boundary.content_mask.bounds + delta;
        }
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            backdrop_filters_start: 0,
            backdrop_filters_iter: self.backdrop_filters.iter().peekable(),
            filter_boundaries_start: 0,
            filter_boundaries_iter: self.filter_boundaries.iter().peekable(),
            offscreen_surfaces_start: 0,
            offscreen_surfaces_iter: self.offscreen_surfaces.iter().peekable(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default, Hash)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    // Lowest discriminant: at an equal order, a content-filter group-start is emitted before
    // the group's own content so the renderer redirects rendering before any child draws.
    FilterBoundaryStart,
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    OffscreenSurface,
    BackdropFilter,
    // Highest discriminant: at an equal order, a group-end is emitted after the group's content
    // so the renderer composites the filtered group only once every child has been drawn.
    FilterBoundaryEnd,
}

#[derive(Clone)]
pub(crate) enum PaintOperation {
    Primitive(Primitive),
    StartLayer(Bounds<ScaledPixels>),
    EndLayer,
    /// The sprite of `kind` inserted just before animates.
    AnimateSprite {
        kind: AnimatedSpriteKind,
        opacity: f32,
        animation: SpriteMotion,
    },
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(Path<ScaledPixels>),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    BackdropFilter(BackdropFilter),
    FilterBoundary(FilterBoundary),
    OffscreenSurface(OffscreenSurface),
}

#[expect(missing_docs)]
impl Primitive {
    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::BackdropFilter(filter) => &filter.bounds,
            Primitive::FilterBoundary(boundary) => &boundary.bounds,
            Primitive::OffscreenSurface(surface) => &surface.bounds,
        }
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::BackdropFilter(filter) => &filter.content_mask,
            Primitive::FilterBoundary(boundary) => &boundary.content_mask,
            Primitive::OffscreenSurface(surface) => &surface.content_mask,
        }
    }

    fn translate(&mut self, delta: Point<ScaledPixels>) {
        match self {
            Primitive::Shadow(shadow) => {
                shadow.bounds = shadow.bounds + delta;
                shadow.content_mask.bounds = shadow.content_mask.bounds + delta;
            }
            Primitive::Quad(quad) => {
                quad.bounds = quad.bounds + delta;
                quad.content_mask.bounds = quad.content_mask.bounds + delta;
            }
            Primitive::Path(path) => path.translate(delta),
            Primitive::Underline(underline) => {
                underline.bounds = underline.bounds + delta;
                underline.content_mask.bounds = underline.content_mask.bounds + delta;
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.bounds = sprite.bounds + delta;
                sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.bounds = sprite.bounds + delta;
                sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.bounds = sprite.bounds + delta;
                sprite.content_mask.bounds = sprite.content_mask.bounds + delta;
            }
            Primitive::Surface(surface) => {
                surface.bounds = surface.bounds + delta;
                surface.content_mask.bounds = surface.content_mask.bounds + delta;
            }
            Primitive::OffscreenSurface(surface) => {
                surface.bounds = surface.bounds + delta;
                surface.content_mask.bounds = surface.content_mask.bounds + delta;
            }
            Primitive::BackdropFilter(filter) => {
                filter.bounds = filter.bounds + delta;
                filter.content_mask.bounds = filter.content_mask.bounds + delta;
            }
            Primitive::FilterBoundary(boundary) => {
                boundary.bounds = boundary.bounds + delta;
                boundary.content_mask.bounds = boundary.content_mask.bounds + delta;
            }
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, Path<ScaledPixels>>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    backdrop_filters_start: usize,
    backdrop_filters_iter: Peekable<slice::Iter<'a, BackdropFilter>>,
    filter_boundaries_start: usize,
    filter_boundaries_iter: Peekable<slice::Iter<'a, FilterBoundary>>,
    offscreen_surfaces_start: usize,
    offscreen_surfaces_iter: Peekable<slice::Iter<'a, OffscreenSurface>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (self.paths_iter.peek().map(|q| q.order), PrimitiveKind::Path),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.backdrop_filters_iter.peek().map(|f| f.order),
                PrimitiveKind::BackdropFilter,
            ),
            (
                self.filter_boundaries_iter.peek().map(|b| b.order),
                // The same vec yields both start and end markers; the discriminant decides
                // where the next marker sorts relative to draw batches at an equal order
                // (start before content, end after).
                match self.filter_boundaries_iter.peek() {
                    Some(boundary) if boundary.is_start => PrimitiveKind::FilterBoundaryStart,
                    _ => PrimitiveKind::FilterBoundaryEnd,
                },
            ),
            (
                self.offscreen_surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::OffscreenSurface,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::BackdropFilter => {
                let backdrop_filters_start = self.backdrop_filters_start;
                let mut backdrop_filters_end = backdrop_filters_start + 1;
                self.backdrop_filters_iter.next();
                while self
                    .backdrop_filters_iter
                    .next_if(|filter| (filter.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    backdrop_filters_end += 1;
                }
                self.backdrop_filters_start = backdrop_filters_end;
                Some(PrimitiveBatch::BackdropFilters(
                    backdrop_filters_start..backdrop_filters_end,
                ))
            }
            // Boundaries are emitted one at a time (never merged) so the renderer can switch
            // render targets at exactly the right point in the batch stream.
            PrimitiveKind::FilterBoundaryStart | PrimitiveKind::FilterBoundaryEnd => {
                let index = self.filter_boundaries_start;
                self.filter_boundaries_iter.next();
                self.filter_boundaries_start = index + 1;
                Some(PrimitiveBatch::FilterBoundary(index))
            }
            PrimitiveKind::OffscreenSurface => {
                let surfaces_start = self.offscreen_surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.offscreen_surfaces_iter.next();
                while self
                    .offscreen_surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.offscreen_surfaces_start = surfaces_end;
                Some(PrimitiveBatch::OffscreenSurfaces(
                    surfaces_start..surfaces_end,
                ))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    BackdropFilters(Range<usize>),
    /// A single content-filter group boundary; index into [`Scene::filter_boundaries`]. Read
    /// `is_start` to tell whether this opens the group (switch render target) or closes it
    /// (filter the offscreen target and composite it back).
    FilterBoundary(usize),
    OffscreenSurfaces(Range<usize>),
}

#[derive(Default, Debug, Copy, Clone, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: u32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: Corners<ScaledPixels>,
    /// 0 = drop shadow (rendered outside the element), 1 = inset shadow (rendered inside).
    pub inset: u32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// A backdrop filter blurs (and may otherwise filter) the content already rendered behind
/// `bounds`, compositing the result into a rounded rectangle — the frosted-glass effect.
/// Emitted by [`crate::Window::paint_backdrop_filter`]; produces the CSS `backdrop-filter` effect.
#[derive(Default, Debug, Clone)]
#[expect(missing_docs)]
pub struct BackdropFilter {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    /// The filter chain applied to the backdrop, in scene (device-pixel) space. Identity filters
    /// are dropped at paint time, so a `BackdropFilter` is only emitted when this holds a blur.
    ///
    /// Inline capacity is 4: a `SmallVec<[ScaledFilter; 4]>` is the same size as capacity 1 here
    /// (the heap repr already occupies that space), so chains up to 4 filters avoid allocating
    /// at no extra struct size.
    pub filters: SmallVec<[ScaledFilter; 4]>,
    /// Element opacity captured at paint time, multiplied into the composited result.
    pub opacity: f32,
}

impl From<BackdropFilter> for Primitive {
    fn from(filter: BackdropFilter) -> Self {
        Primitive::BackdropFilter(filter)
    }
}

/// The start or end marker of a content-filter (`filter`) isolation group. The element's
/// subtree is painted between a matched start/end pair; the renderer redirects that span into
/// an offscreen target, filters it, and composites it back at `bounds`. Produces the CSS
/// `filter` effect (e.g. blurring the element and its children as a single group).
#[derive(Debug, Clone)]
#[expect(missing_docs)]
pub struct FilterBoundary {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    /// The filter chain applied to the isolated group, in scene (device-pixel) space. Identity
    /// filters are dropped at paint time, so a `FilterBoundary` is only emitted when this holds a
    /// blur.
    /// Inline capacity 4 (same struct size as 1 here — see [`BackdropFilter::filters`]).
    pub filters: SmallVec<[ScaledFilter; 4]>,
    pub opacity: f32,
    /// `true` for the start marker (opens the group), `false` for the end marker (closes it).
    pub is_start: bool,
}

impl From<FilterBoundary> for Primitive {
    fn from(boundary: FilterBoundary) -> Self {
        Primitive::FilterBoundary(boundary)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(mut self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub tile: AtlasTile,
    pub transformation: TransformationMatrix,
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub tile: AtlasTile,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub grayscale: bool,
    /// Whether the texture is sampled at the nearest texel rather than filtered linearly, so that
    /// an enlarged image shows each of its pixels as a block of device pixels. It fills a byte of
    /// `grayscale`'s padding, which the shaders read as one word of flags.
    pub nearest: bool,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub tile: AtlasTile,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(target_os = "macos")]
    pub image_buffer: core_video::pixel_buffer::CVPixelBuffer,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub texture: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub texture_size: Size<crate::DevicePixels>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs)]
pub struct OffscreenSurfaceId(pub u64);

impl OffscreenSurfaceId {
    /// The id of the surface that holds the backgrounds of the surface with this id while it is
    /// painted in a background layer (`Window::with_background_layer`).
    pub fn background_layer(self) -> Self {
        Self(self.0.rotate_left(29) ^ 0x6a09_e667_f3bc_c909)
    }
}

#[derive(Clone)]
#[expect(missing_docs)]
pub struct OffscreenSurface {
    pub order: DrawOrder,
    pub id: OffscreenSurfaceId,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub size: Size<DevicePixels>,
    pub opacity: f32,
    pub scene: Option<Arc<Scene>>,
    /// What gives the surface its opacity as frames are presented, in place of `opacity`.
    pub opacity_animation: Option<OpacityAnimation>,
}

impl From<OffscreenSurface> for Primitive {
    fn from(surface: OffscreenSurface) -> Self {
        Primitive::OffscreenSurface(surface)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs)]
pub struct PathId(pub usize);

/// A line made up of a series of vertices and control points.
#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct Path<P: Clone + Debug + Default + PartialEq> {
    pub id: PathId,
    pub order: DrawOrder,
    pub bounds: Bounds<P>,
    pub content_mask: ContentMask<P>,
    pub vertices: Vec<PathVertex<P>>,
    pub color: Background,
    start: Point<P>,
    current: Point<P>,
    contour_count: usize,
}

impl Path<Pixels> {
    /// Create a new path with the given starting point.
    pub fn new(start: Point<Pixels>) -> Self {
        Self {
            id: PathId(0),
            order: DrawOrder::default(),
            vertices: Vec::new(),
            start,
            current: start,
            bounds: Bounds {
                origin: start,
                size: Default::default(),
            },
            content_mask: Default::default(),
            color: Default::default(),
            contour_count: 0,
        }
    }

    /// Scale this path by the given factor.
    pub fn scale(&self, factor: f32) -> Path<ScaledPixels> {
        Path {
            id: self.id,
            order: self.order,
            bounds: self.bounds.scale(factor),
            content_mask: self.content_mask.scale(factor),
            vertices: self
                .vertices
                .iter()
                .map(|vertex| vertex.scale(factor))
                .collect(),
            start: self.start.map(|start| start.scale(factor)),
            current: self.current.scale(factor),
            contour_count: self.contour_count,
            color: self.color,
        }
    }

    /// Move the start, current point to the given point.
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        self.start = to;
        self.current = to;
    }

    /// Draw a straight line from the current point to the given point.
    pub fn line_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }
        self.current = to;
    }

    /// Draw a curve from the current point to the given point, using the given control point.
    pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }

        self.push_triangle(
            (self.current, ctrl, to),
            (point(0., 0.), point(0.5, 0.), point(1., 1.)),
        );
        self.current = to;
    }

    /// Push a triangle to the Path.
    pub fn push_triangle(
        &mut self,
        xy: (Point<Pixels>, Point<Pixels>, Point<Pixels>),
        st: (Point<f32>, Point<f32>, Point<f32>),
    ) {
        self.bounds = self
            .bounds
            .union(&Bounds {
                origin: xy.0,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.1,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.2,
                size: Default::default(),
            });

        self.vertices.push(PathVertex {
            xy_position: xy.0,
            st_position: st.0,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.1,
            st_position: st.1,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.2,
            st_position: st.2,
            content_mask: Default::default(),
        });
    }
}

impl<T> Path<T>
where
    T: Clone + Debug + Default + PartialEq + PartialOrd + Add<T, Output = T> + Sub<Output = T>,
{
    #[allow(unused)]
    #[expect(missing_docs)]
    pub fn clipped_bounds(&self) -> Bounds<T> {
        self.bounds.intersect(&self.content_mask.bounds)
    }
}

impl Path<ScaledPixels> {
    fn translate(&mut self, delta: Point<ScaledPixels>) {
        self.bounds = self.bounds + delta;
        self.content_mask.bounds = self.content_mask.bounds + delta;
        self.start += delta;
        self.current += delta;
        for vertex in &mut self.vertices {
            vertex.xy_position += delta;
            vertex.content_mask.bounds = vertex.content_mask.bounds + delta;
        }
    }
}

impl From<Path<ScaledPixels>> for Primitive {
    fn from(path: Path<ScaledPixels>) -> Self {
        Primitive::Path(path)
    }
}

#[derive(Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathVertex<P: Clone + Debug + Default + PartialEq> {
    pub xy_position: Point<P>,
    pub st_position: Point<f32>,
    pub content_mask: ContentMask<P>,
}

#[expect(missing_docs)]
impl PathVertex<Pixels> {
    pub fn scale(&self, factor: f32) -> PathVertex<ScaledPixels> {
        PathVertex {
            xy_position: self.xy_position.scale(factor),
            st_position: self.st_position,
            content_mask: self.content_mask.scale(factor),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Point, Size};

    fn sp(value: f32) -> ScaledPixels {
        ScaledPixels(value)
    }

    /// All test primitives cover the same region so the bounds tree assigns strictly
    /// increasing orders in insertion order — making the expected batch order deterministic.
    fn full_bounds() -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: sp(0.0),
                y: sp(0.0),
            },
            size: Size {
                width: sp(100.0),
                height: sp(100.0),
            },
        }
    }

    fn mask() -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: full_bounds(),
        }
    }

    fn offscreen(id: u64, scene: Option<Arc<Scene>>) -> OffscreenSurface {
        OffscreenSurface {
            order: 0,
            id: OffscreenSurfaceId(id),
            bounds: full_bounds(),
            content_mask: mask(),
            size: crate::size(DevicePixels(100), DevicePixels(100)),
            opacity: 1.0,
            scene,
            opacity_animation: None,
        }
    }

    fn subpixel_glyph(x: f32, tile: u32) -> SubpixelSprite {
        SubpixelSprite {
            order: 0,
            pad: 0,
            bounds: Bounds {
                origin: Point {
                    x: sp(x),
                    y: sp(0.0),
                },
                size: Size {
                    width: sp(5.0),
                    height: sp(5.0),
                },
            },
            content_mask: mask(),
            color: crate::black(),
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Subpixel,
                },
                tile_id: crate::TileId(tile),
                padding: 0,
                bounds: Default::default(),
            },
            transformation: TransformationMatrix::unit(),
        }
    }

    #[test]
    fn a_paced_colour_animation_says_when_the_scene_changes_next() {
        let red = crate::hsla(0.0, 1.0, 0.5, 1.0);
        let now = std::time::Instant::now();
        let later = now + std::time::Duration::from_millis(250);
        let scene_with = |next_change| {
            let mut scene = Scene::default();
            scene.insert_primitive(subpixel_glyph(0.0, 1));
            scene.animate_sprite(
                AnimatedSpriteKind::Subpixel,
                0,
                1.0,
                SpriteMotion::Color(ColorAnimation::paced(move |_| ColorFrame {
                    color: red,
                    next_change,
                })),
            );
            scene.finish();
            scene
        };
        assert_eq!(scene_with(Some(later)).animate(now), Some(later));
        let mut settled = scene_with(None);
        assert_eq!(
            settled.animate(now),
            None,
            "a settled glyph presents no more frames"
        );
        assert_eq!(settled.subpixel_sprites[0].color, red);
        // One that changes continuously asks for every frame.
        let mut scene = scene_with(Some(later));
        scene.insert_primitive(subpixel_glyph(10.0, 2));
        scene.animate_sprite(
            AnimatedSpriteKind::Subpixel,
            1,
            1.0,
            SpriteMotion::Color(ColorAnimation::new(move |_| red)),
        );
        assert_eq!(scene.animate(now), Some(now));
    }

    #[test]
    fn colour_animation_follows_its_glyph_through_sorting_and_replay() {
        let red = crate::hsla(0.0, 1.0, 0.5, 1.0);
        let animation = ColorAnimation::new(move |_| red);
        let mut scene = Scene::default();
        // Apart, the glyphs share an order and sort by their tiles, the animated one last.
        for (x, tile) in [(0.0, 3), (10.0, 1), (20.0, 2)] {
            scene.insert_primitive(subpixel_glyph(x, tile));
            if tile == 3 {
                scene.animate_sprite(
                    AnimatedSpriteKind::Subpixel,
                    scene.subpixel_sprites.len() - 1,
                    0.5,
                    SpriteMotion::Color(animation.clone()),
                );
            }
        }
        let mut replayed = Scene::default();
        replayed.replay(0..scene.len(), &scene);
        for scene in [&mut scene, &mut replayed] {
            scene.finish();
            scene.animate(std::time::Instant::now());
            let tiles: Vec<_> = scene
                .subpixel_sprites
                .iter()
                .map(|s| s.tile.tile_id.0)
                .collect();
            assert_eq!(tiles, [1, 2, 3]);
            assert_eq!(scene.subpixel_sprites[2].color, red.opacity(0.5));
            assert_eq!(scene.subpixel_sprites[0].color, crate::black());
            assert_eq!(
                scene.subpixel_sprites[2].transformation,
                TransformationMatrix::unit(),
                "a colour animation leaves the transformation"
            );
        }
    }

    #[test]
    fn inherited_offscreen_capture_survives_replay_and_yields_to_new_content() {
        let capture = Arc::new(Scene::default());
        let mut previous = Scene::default();
        previous.insert_primitive(offscreen(1, Some(capture.clone())));
        let mut next = Scene::default();
        next.insert_primitive(offscreen(1, None));
        next.inherit_offscreen_scenes(&previous);

        let mut replayed = Scene::default();
        replayed.replay(0..next.len(), &next);
        assert!(Arc::ptr_eq(
            replayed.offscreen_surfaces[0].scene.as_ref().unwrap(),
            &capture,
        ));

        let newer = Arc::new(Scene::default());
        let mut changed = Scene::default();
        changed.insert_primitive(offscreen(1, Some(newer.clone())));
        changed.inherit_offscreen_scenes(&next);
        assert!(Arc::ptr_eq(
            changed.offscreen_surfaces[0].scene.as_ref().unwrap(),
            &newer,
        ));

        let mut resized = Scene::default();
        let mut surface = offscreen(1, None);
        surface.size.width = DevicePixels(200);
        resized.insert_primitive(surface);
        resized.inherit_offscreen_scenes(&next);
        assert!(resized.offscreen_surfaces[0].scene.is_none());
    }

    #[test]
    fn fresh_parent_capture_inherits_unpresented_child_without_changing_shared_scene() {
        let capture = Arc::new(Scene::default());
        let mut previous_parent = Scene::default();
        previous_parent.insert_primitive(offscreen(2, Some(capture.clone())));
        let mut previous = Scene::default();
        previous.insert_primitive(offscreen(1, Some(Arc::new(previous_parent))));

        let mut fresh_parent = Scene::default();
        fresh_parent.insert_primitive(offscreen(2, None));
        let shared_parent = Arc::new(fresh_parent);
        let mut next = Scene::default();
        let mut resized_parent = offscreen(1, Some(shared_parent.clone()));
        resized_parent.size.width = DevicePixels(200);
        next.insert_primitive(resized_parent);
        next.inherit_offscreen_scenes(&previous);

        let parent = next.offscreen_surfaces[0].scene.as_ref().unwrap();
        assert!(Arc::ptr_eq(
            parent.offscreen_surfaces[0].scene.as_ref().unwrap(),
            &capture,
        ));
        assert!(shared_parent.offscreen_surfaces[0].scene.is_none());
        let mut replayed = Scene::default();
        replayed.replay(0..parent.len(), parent);
        assert!(Arc::ptr_eq(
            replayed.offscreen_surfaces[0].scene.as_ref().unwrap(),
            &capture,
        ));
    }

    fn quad() -> Quad {
        Quad {
            bounds: full_bounds(),
            content_mask: mask(),
            ..Default::default()
        }
    }

    fn fading(id: u64, opacity: f32) -> OffscreenSurface {
        OffscreenSurface {
            opacity_animation: Some(OpacityAnimation::new(move |_| OpacityFrame {
                opacity,
                next_change: None,
            })),
            ..offscreen(id, None)
        }
    }

    fn window_size() -> Size<DevicePixels> {
        crate::size(DevicePixels(100), DevicePixels(100))
    }

    #[test]
    fn what_is_below_the_lowest_animation_moves_into_one_surface() {
        let red = crate::hsla(0.0, 1.0, 0.5, 1.0);
        let mut scene = Scene::default();
        scene.insert_primitive(quad());
        scene.insert_primitive(subpixel_glyph(0.0, 1));
        scene.insert_primitive(fading(7, 0.5));
        // A glyph painted afterwards over the surface, which animates its colour.
        scene.insert_primitive(subpixel_glyph(0.0, 2));
        scene.animate_sprite(
            AnimatedSpriteKind::Subpixel,
            scene.subpixel_sprites.len() - 1,
            1.0,
            SpriteMotion::Color(ColorAnimation::new(move |_| red)),
        );
        scene.insert_primitive(detached_quad());
        scene.finish();
        let operations = scene.len();

        assert!(scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        let below = &scene.offscreen_surfaces[0];
        assert_eq!(below.id, OffscreenSurfaceId(99));
        let cached = below.scene.as_deref().unwrap();
        assert_eq!(
            cached.quads.len(),
            2,
            "the detached quad sorts below the surface too"
        );
        assert_eq!(cached.subpixel_sprites.len(), 1);
        assert!(scene.quads.is_empty());
        assert_eq!(
            scene
                .offscreen_surfaces
                .iter()
                .map(|s| s.id.0)
                .collect::<Vec<_>>(),
            [99, 7]
        );
        assert!(scene.offscreen_surfaces[0].order < scene.offscreen_surfaces[1].order);
        assert_eq!(scene.len(), operations, "what a later frame replays stays");

        // The animated glyph keeps its animation where it moved to, and an animated glyph
        // changes in every frame.
        let now = std::time::Instant::now();
        assert_eq!(scene.animate(now), Some(now));
        assert_eq!(scene.subpixel_sprites.len(), 1);
        assert_eq!(scene.subpixel_sprites[0].color, red);
        assert_eq!(scene.offscreen_surfaces[1].opacity, 0.5);
    }

    fn strip(x: f32, width: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: sp(x),
                y: sp(0.0),
            },
            size: Size {
                width: sp(width),
                height: sp(10.0),
            },
        }
    }

    #[test]
    fn only_what_overlaps_an_animation_above_it_stays_out_of_the_texture() {
        let quad_at = |x: f32, width: f32, order: DrawOrder| Quad {
            order,
            bounds: strip(x, width),
            content_mask: mask(),
            background: crate::red().into(),
            ..Default::default()
        };
        let mut scene = Scene::default();
        scene.quads = vec![
            quad_at(0.0, 100.0, 1),
            // Above the animation in order, but apart from it.
            quad_at(50.0, 10.0, 2),
            // Over the animation, and over that.
            quad_at(5.0, 10.0, 3),
            quad_at(14.0, 16.0, 4),
            quad_at(70.0, 10.0, 6),
        ];
        scene.offscreen_surfaces = vec![OffscreenSurface {
            order: 2,
            bounds: strip(0.0, 10.0),
            ..fading(7, 1.0)
        }];
        scene.animated_surfaces = 1;
        // Apart from what stays, but its blur reads what stays.
        scene.backdrop_filters = vec![BackdropFilter {
            order: 5,
            bounds: strip(40.0, 8.0),
            filters: smallvec::smallvec![ScaledFilter::Blur(sp(3.0))],
            ..backdrop()
        }];

        assert!(scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        let xs = |quads: &[Quad]| {
            quads
                .iter()
                .map(|q| q.bounds.origin.x.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(xs(&scene.quads), [5.0, 14.0]);
        assert_eq!(scene.backdrop_filters.len(), 1);
        let cached = scene.offscreen_surfaces[0].scene.clone().unwrap();
        assert_eq!(xs(&cached.quads), [0.0, 50.0, 70.0], "in their own order");
        assert!(cached.backdrop_filters.is_empty());
        assert_eq!(
            scene
                .offscreen_surfaces
                .iter()
                .map(|s| s.id.0)
                .collect::<Vec<_>>(),
            [99, 7]
        );
    }

    #[test]
    fn a_filter_group_around_an_animation_stays_whole() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad());
        scene.insert_primitive(boundary(true));
        scene.insert_primitive(quad());
        scene.insert_primitive(fading(7, 1.0));
        scene.insert_primitive(boundary(false));
        scene.finish();
        assert!(!scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        assert_eq!(scene.quads.len(), 2);
        assert_eq!(scene.offscreen_surfaces.len(), 1);
    }

    #[test]
    fn a_scene_without_animations_or_with_nothing_below_them_is_left_whole() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad());
        scene.finish();
        assert!(!scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        let mut scene = Scene::default();
        scene.insert_primitive(fading(7, 1.0));
        scene.insert_primitive(Quad {
            background: crate::red().into(),
            ..quad()
        });
        scene.finish();
        assert!(!scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        assert_eq!(scene.animate(std::time::Instant::now()), None);
    }

    #[test]
    fn a_border_around_an_animation_goes_into_the_texture() {
        let square = |x: f32, y: f32, side: f32| Bounds {
            origin: Point { x: sp(x), y: sp(y) },
            size: Size {
                width: sp(side),
                height: sp(side),
            },
        };
        let border = |bounds| Quad {
            bounds,
            border_widths: Edges::all(sp(2.0)),
            border_color: crate::black(),
            ..quad()
        };
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            background: crate::red().into(),
            ..quad()
        });
        scene.insert_primitive(OffscreenSurface {
            bounds: square(40.0, 40.0, 10.0),
            ..fading(7, 1.0)
        });
        scene.insert_primitive(border(full_bounds()));
        // One whose left side crosses the animation.
        scene.insert_primitive(border(square(45.0, 30.0, 30.0)));
        scene.finish();
        assert!(scene.cache_below_animations(OffscreenSurfaceId(99), window_size()));
        assert_eq!(scene.quads.len(), 1);
        assert_eq!(scene.quads[0].bounds, square(45.0, 30.0, 30.0));
        let cached = scene.offscreen_surfaces[0].scene.clone().unwrap();
        assert_eq!(cached.quads.len(), 2);
    }

    /// A 100x100 quad whose bounds don't overlap `full_bounds()` (used to exercise the
    /// order-reuse path: non-overlapping content reuses low draw-orders).
    fn detached_quad() -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: sp(200.0),
                y: sp(200.0),
            },
            size: Size {
                width: sp(100.0),
                height: sp(100.0),
            },
        };
        Quad {
            bounds,
            content_mask: ContentMask { bounds },
            ..Default::default()
        }
    }

    fn boundary(is_start: bool) -> FilterBoundary {
        FilterBoundary {
            order: 0,
            bounds: full_bounds(),
            content_mask: mask(),
            corner_radii: Corners::default(),
            filters: smallvec::smallvec![ScaledFilter::Blur(sp(8.0))],
            opacity: 1.0,
            is_start,
        }
    }

    fn backdrop() -> BackdropFilter {
        BackdropFilter {
            bounds: full_bounds(),
            content_mask: mask(),
            corner_radii: Corners::default(),
            filters: smallvec::smallvec![ScaledFilter::Blur(sp(20.0))],
            opacity: 1.0,
            ..Default::default()
        }
    }

    fn batch_kinds(scene: &mut Scene) -> Vec<&'static str> {
        scene.finish();
        scene
            .batches()
            .map(|batch| match batch {
                PrimitiveBatch::Quads(_) => "quad",
                PrimitiveBatch::BackdropFilters(_) => "backdrop",
                PrimitiveBatch::FilterBoundary(ix) => {
                    if scene.filter_boundaries[ix].is_start {
                        "start"
                    } else {
                        "end"
                    }
                }
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn content_filter_group_brackets_its_children() {
        let mut scene = Scene::default();
        // Background painted before the filtered element.
        scene.insert_primitive(quad());
        // A content-filtered element: start marker, its child, end marker.
        scene.insert_primitive(boundary(true));
        scene.insert_primitive(quad());
        scene.insert_primitive(boundary(false));

        // The start must precede the group's child and the end must follow it, so the
        // renderer can redirect rendering for exactly the group's span.
        assert_eq!(
            batch_kinds(&mut scene),
            vec!["quad", "start", "quad", "end"]
        );
    }

    // Note: this validates only the *scene ordering* of nested filter boundaries (start/child/
    // end interleaving), not that a renderer actually isolates both levels — that depends on the
    // backend's group-texture pool (see MAX_FILTER_DEPTH) and is exercised by the `blur` example.
    #[test]
    fn nested_content_filters_emit_well_nested_ordering() {
        let mut scene = Scene::default();
        scene.insert_primitive(boundary(true)); // outer start
        scene.insert_primitive(quad()); // outer child
        scene.insert_primitive(boundary(true)); // inner start
        scene.insert_primitive(quad()); // inner child
        scene.insert_primitive(boundary(false)); // inner end
        scene.insert_primitive(boundary(false)); // outer end

        assert_eq!(
            batch_kinds(&mut scene),
            vec!["start", "quad", "start", "quad", "end", "end"]
        );
    }

    #[test]
    fn content_after_a_filter_group_sorts_above_it() {
        let mut scene = Scene::default();
        // A content-filtered element: start marker, its child, end marker.
        scene.insert_primitive(boundary(true));
        scene.insert_primitive(quad());
        scene.insert_primitive(boundary(false));
        // A sibling painted after the group that does NOT overlap it. Without the close-time
        // order-floor it would reuse the lowest order, tie with the start marker, and be swept
        // into the group (start, quad, quad, end); it must instead sort after the end marker.
        scene.insert_primitive(detached_quad());

        assert_eq!(
            batch_kinds(&mut scene),
            vec!["start", "quad", "end", "quad"]
        );
    }

    #[test]
    fn backdrop_filter_sorts_before_a_later_overlapping_quad() {
        let mut scene = Scene::default();
        // Content behind the frosted panel.
        scene.insert_primitive(quad());
        // The panel: its backdrop snapshot, then its (translucent) background quad on top.
        scene.insert_primitive(backdrop());
        scene.insert_primitive(quad());

        assert_eq!(batch_kinds(&mut scene), vec!["quad", "backdrop", "quad"]);
    }

    fn live_ids(scene: &Scene) -> Vec<u64> {
        let mut ids = Vec::new();
        scene.for_each_live_offscreen_surface(&mut |id| ids.push(id.0));
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    #[test]
    fn presented_surfaces_keep_the_textures_they_were_rendered_with() {
        let mut innermost = Scene::default();
        innermost.insert_primitive(quad());
        let mut inner = Scene::default();
        inner.insert_primitive(offscreen(3, Some(Arc::new(innermost))));
        let mut nested = Scene::default();
        nested.insert_primitive(offscreen(2, Some(Arc::new(inner))));
        let mut scene = Scene::default();
        scene.insert_primitive(offscreen(1, Some(Arc::new(nested))));
        scene.finish();
        assert_eq!(live_ids(&scene), vec![1, 2, 3]);

        // Presenting the frame again renders none of its surfaces, and keeps the textures that
        // a later render of the outer surface composites.
        scene.forget_presented_offscreen_scenes();
        assert!(scene.offscreen_surfaces[0].scene.is_none());
        assert_eq!(live_ids(&scene), vec![1, 2, 3]);
        scene.forget_presented_offscreen_scenes();
        assert_eq!(live_ids(&scene), vec![1, 2, 3]);

        // The next frame keeps only what it paints.
        scene.clear();
        scene.insert_primitive(offscreen(1, None));
        assert_eq!(live_ids(&scene), vec![1]);
    }
}
