use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, Bounds, ContentMask, Context, Element, ElementId,
    Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement, LayoutId,
    OffscreenSurfaceId, PaintIndex, Pixels, PrepaintStateIndex, Render, Style, StyleRefinement,
    TextStyle, WeakEntity,
};
use crate::{Empty, Window};
use anyhow::Result;
use collections::FxHashSet;
use refineable::Refineable;
use std::mem;
use std::rc::Rc;
use std::{any::TypeId, fmt, ops::Range};

struct AnyViewState {
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    cache_key: ViewCacheKey,
    accessed_entities: FxHashSet<EntityId>,
}

#[derive(Default)]
struct ViewCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    offscreen_surface: Option<OffscreenSurfaceId>,
}

/// A dynamically-typed handle to a view, which can be downcast to a [Entity] for a specific type.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    cached_style: Option<Rc<StyleRefinement>>,
    offscreen_surface: Option<OffscreenSurfaceId>,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
            cached_style: None,
            offscreen_surface: None,
        }
    }
}

impl AnyView {
    /// Indicate that this view should be cached when using it as an element.
    /// When using this method, the view's previous layout and paint will be recycled from the previous frame if [Context::notify] has not been called since it was rendered.
    /// The one exception is when [Window::refresh] is called, in which case caching is ignored.
    pub fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style.into());
        self.offscreen_surface = None;
        self
    }

    /// Cache this view's layout and pixels in a viewport-sized GPU surface.
    /// Unchanged frames composite the surface while retaining hitboxes and input
    /// handlers. Invalidation follows [`Self::cached`]. The style must provide
    /// the viewport size and the surface id must be unique within the window.
    pub fn cached_offscreen(mut self, style: StyleRefinement, id: OffscreenSurfaceId) -> Self {
        self.cached_style = Some(style.into());
        self.offscreen_surface = Some(id);
        self
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
                cached_style: self.cached_style,
                offscreen_surface: self.offscreen_surface,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// Gets the entity id of this handle.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

impl Element for AnyView {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        Some(ElementId::View(self.entity_id()))
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        window.with_rendered_view(self.entity_id(), |window| {
            // Disable caching when inspecting so that mouse_hit_test has all hitboxes.
            let caching_disabled = window.is_inspector_picking(cx);
            match self.cached_style.as_ref() {
                Some(style) if !caching_disabled => {
                    let mut root_style = Style::default();
                    root_style.refine(style);
                    let layout_id = window.request_layout(root_style, None, cx);
                    (layout_id, None)
                }
                _ => {
                    let mut element = (self.render)(self, window, cx);
                    let layout_id = element.request_layout(window, cx);
                    (layout_id, Some(element))
                }
            }
        })
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        window.set_view_id(self.entity_id());
        window.with_rendered_view(self.entity_id(), |window| {
            if let Some(mut element) = element.take() {
                element.prepaint(window, cx);
                return Some(element);
            }

            window.with_element_state::<AnyViewState, _>(
                global_id.unwrap(),
                |element_state, window| {
                    let content_mask = window.content_mask();
                    let text_style = window.text_style();

                    if let Some(mut element_state) = element_state
                        && element_state.cache_key.bounds == bounds
                        && element_state.cache_key.content_mask == content_mask
                        && element_state.cache_key.text_style == text_style
                        && element_state.cache_key.offscreen_surface == self.offscreen_surface
                        && !window.dirty_views.contains(&self.entity_id())
                        && !window.refreshing
                    {
                        let prepaint_start = window.prepaint_index();
                        window.reuse_prepaint(element_state.prepaint_range.clone());
                        cx.entities
                            .extend_accessed(&element_state.accessed_entities);
                        let prepaint_end = window.prepaint_index();
                        element_state.prepaint_range = prepaint_start..prepaint_end;

                        return (None, element_state);
                    }

                    let refreshing = mem::replace(&mut window.refreshing, true);
                    let prepaint_start = window.prepaint_index();
                    let (mut element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                        let mut element = (self.render)(self, window, cx);
                        element.layout_as_root(bounds.size.into(), window, cx);
                        element.prepaint_at(bounds.origin, window, cx);
                        element
                    });

                    let prepaint_end = window.prepaint_index();
                    window.refreshing = refreshing;

                    (
                        Some(element),
                        AnyViewState {
                            accessed_entities,
                            prepaint_range: prepaint_start..prepaint_end,
                            paint_range: PaintIndex::default()..PaintIndex::default(),
                            cache_key: ViewCacheKey {
                                bounds,
                                content_mask,
                                text_style,
                                offscreen_surface: self.offscreen_surface,
                            },
                        },
                    )
                },
            )
        })
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.with_rendered_view(self.entity_id(), |window| {
            let caching_disabled = window.is_inspector_picking(cx);
            if self.cached_style.is_some() && !caching_disabled {
                window.with_element_state::<AnyViewState, _>(
                    global_id.unwrap(),
                    |element_state, window| {
                        let mut element_state = element_state.unwrap();

                        let paint_start = window.paint_index();

                        if let Some(element) = element {
                            let refreshing = mem::replace(&mut window.refreshing, true);
                            if let Some(id) = self.offscreen_surface {
                                window.paint_offscreen(id, bounds, true, |window| {
                                    element.paint(window, cx);
                                });
                            } else {
                                element.paint(window, cx);
                            }
                            window.refreshing = refreshing;
                        } else if let Some(id) = self.offscreen_surface {
                            // Retain event handlers and element state without replaying the
                            // captured drawing commands into either the frame or the texture.
                            window.reuse_paint_without_scene(element_state.paint_range.clone());
                            window.paint_offscreen(id, bounds, false, |_| {});
                        } else {
                            window.reuse_paint(element_state.paint_range.clone());
                        }

                        let paint_end = window.paint_index();
                        element_state.paint_range = paint_start..paint_end;

                        ((), element_state)
                    },
                )
            } else {
                element.as_mut().unwrap().paint(window, cx);
            }
        });
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = AnyView;

    fn into_element(self) -> Self::Element {
        self.into()
    }
}

impl IntoElement for AnyView {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

/// A weak, dynamically-typed view handle that does not prevent the view from being released.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
}

impl AnyWeakView {
    /// Convert to a strongly-typed handle if the referenced view has not yet been released.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
            cached_style: None,
            offscreen_surface: None,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AppContext, InteractiveElement, MouseButton, ParentElement, Styled, TestAppContext,
        VisualContext, VisualTestContext, div, px, rgb,
    };
    use std::sync::Arc;

    struct SurfaceContent {
        clicks: usize,
    }

    impl Render for SurfaceContent {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .bg(rgb(0x123456))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|view, _, _, cx| {
                        view.clicks += 1;
                        cx.notify();
                    }),
                )
                .child(format!("clicks: {}", self.clicks))
        }
    }

    struct SurfaceRoot {
        content: Entity<SurfaceContent>,
        width: f32,
    }

    const SURFACE_ID: OffscreenSurfaceId = OffscreenSurfaceId(123);

    impl Render for SurfaceRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().w(px(self.width)).h(px(200.)).child(
                AnyView::from(self.content.clone())
                    .cached_offscreen(StyleRefinement::default().size_full(), SURFACE_ID),
            )
        }
    }

    fn surface_captured(window: &Window) -> bool {
        let scene = &window.rendered_frame.scene;
        let surface = scene
            .offscreen_surfaces
            .iter()
            .find(|s| s.id == SURFACE_ID)
            .unwrap();
        assert!(
            scene.quads.is_empty(),
            "content belongs in the texture, not the main scene"
        );
        surface.scene.is_some()
    }

    /// Presents whatever the window has drawn so far. Opening the window draws it without
    /// presenting, and an unpresented capture is carried into the next draw rather than
    /// reused from the texture.
    fn present(cx: &mut VisualTestContext) {
        cx.update(|window, cx| {
            let _ = window.draw(cx);
            window.present();
        });
    }

    fn redraw(cx: &mut VisualTestContext, update: impl FnOnce(&mut App)) -> bool {
        cx.update(|window, cx| {
            // Apply notifications inside the same App update as the explicit draw;
            // otherwise App's effect flush may draw before we inspect the result.
            update(cx);
            let _ = window.draw(cx);
            let captured = surface_captured(window);
            window.present();
            captured
        })
    }

    #[crate::test]
    fn cached_offscreen_reuses_pixels_and_retains_input(cx: &mut TestAppContext) {
        let (root, cx) = cx.add_window_view(|_, cx| SurfaceRoot {
            content: cx.new(|_| SurfaceContent { clicks: 0 }),
            width: 300.,
        });
        cx.run_until_parked();
        present(cx);
        for _ in 0..5 {
            assert!(
                !redraw(cx, |cx| root.update(cx, |_, cx| cx.notify())),
                "unchanged frames only composite the texture"
            );
        }
        let content = root.read_with(cx, |root, _| root.content.clone());
        cx.simulate_mouse_down(
            crate::point(px(20.), px(20.)),
            MouseButton::Left,
            Default::default(),
        );
        assert_eq!(content.read_with(cx, |content, _| content.clicks), 1);
        assert!(
            redraw(cx, |cx| content.update(cx, |content, cx| {
                content.clicks += 1;
                cx.notify();
            })),
            "descendant notifications repaint the surface"
        );
        assert!(!redraw(cx, |cx| root.update(cx, |_, cx| cx.notify())));
        root.update(cx, |root, _| root.width = 400.);
        assert!(
            redraw(cx, |_| {}),
            "resizing reallocates and repaints the surface"
        );
        assert!(!redraw(cx, |cx| root.update(cx, |_, cx| cx.notify())));
        cx.update(|window, cx| {
            window.refresh();
            let _ = window.draw(cx);
            assert!(
                window
                    .rendered_frame
                    .scene
                    .offscreen_surfaces
                    .iter()
                    .any(|surface| surface.id == SURFACE_ID && surface.scene.is_some()),
                "full refresh repaints the surface"
            );
        });
    }

    struct LayeredRoot {
        nested: bool,
    }

    const LAYER_ID: OffscreenSurfaceId = OffscreenSurfaceId(456);
    const NESTED_ID: OffscreenSurfaceId = OffscreenSurfaceId(789);

    impl Render for LayeredRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let nested = self.nested;
            crate::canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let quad_bounds = crate::bounds(bounds.origin, crate::size(px(40.), px(40.)));
                    window.with_background_layer(LAYER_ID, bounds, 0.5, |window| {
                        if nested {
                            window.paint_offscreen(NESTED_ID, quad_bounds, true, |window| {
                                window.paint_quad(crate::fill(quad_bounds, rgb(0x112233)));
                            });
                            return;
                        }
                        window.paint_quad(crate::fill(quad_bounds, rgb(0x112233)));
                        window.paint_quad(
                            crate::fill(quad_bounds, rgb(0x223344))
                                .border_widths(px(2.))
                                .border_color(rgb(0x445566)),
                        );
                        window.with_foreground_quads(|window| {
                            window.paint_quad(crate::fill(quad_bounds, rgb(0x334455)));
                        });
                    });
                },
            )
            .size_full()
        }
    }

    #[crate::test]
    fn background_layer_fades_backgrounds_together_below_the_rest(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| LayeredRoot { nested: false });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let _ = window.draw(cx);
            let scene = &window.rendered_frame.scene;
            let layer = scene
                .offscreen_surfaces
                .iter()
                .find(|surface| surface.id == LAYER_ID)
                .expect("the layer's surface");
            assert_eq!(layer.opacity, 0.5);
            // Both fills, the bordered quad's without its border, are composited in the layer.
            let layer_scene = layer.scene.as_deref().expect("the layer's backgrounds");
            assert_eq!(layer_scene.quads.len(), 2);
            assert!(
                layer_scene
                    .quads
                    .iter()
                    .all(|quad| quad.border_color.is_transparent())
            );
            // The border and the foreground quad stay in the scene, above the layer.
            assert_eq!(scene.quads.len(), 2);
            assert!(scene.quads.iter().all(|quad| quad.order > layer.order));
            assert!(
                scene
                    .quads
                    .iter()
                    .any(|quad| quad.background.is_transparent())
            );
        });
    }

    #[crate::test]
    fn background_layer_of_one_surface_fades_that_surfaces_backgrounds(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| LayeredRoot { nested: true });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let _ = window.draw(cx);
            let scene = &window.rendered_frame.scene;
            // The nested surface keeps what is not a background, here nothing.
            let nested = scene
                .offscreen_surfaces
                .iter()
                .find(|surface| surface.id == NESTED_ID)
                .expect("the nested surface");
            assert!(nested.scene.as_deref().unwrap().quads.is_empty());
            // Its backgrounds are a surface of their own, which takes the layer's place.
            let backgrounds = scene
                .offscreen_surfaces
                .iter()
                .find(|surface| surface.id == NESTED_ID.background_layer())
                .expect("the nested surface's backgrounds");
            assert_eq!(backgrounds.opacity, 0.5);
            assert_eq!(backgrounds.scene.as_deref().unwrap().quads.len(), 1);
            assert!(backgrounds.order < nested.order);
            assert!(
                scene
                    .offscreen_surfaces
                    .iter()
                    .all(|surface| surface.id != LAYER_ID),
                "a layer of one surface needs no texture of its own"
            );
        });
    }

    /// A layer with a surface's backgrounds and a quad of its own, which needs a texture.
    struct ReusedLayerRoot {
        color: u32,
        surface_dirty: bool,
    }

    impl Render for ReusedLayerRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let (color, surface_dirty) = (self.color, self.surface_dirty);
            crate::canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let surface_bounds =
                        crate::bounds(bounds.origin, crate::size(px(40.), px(40.)));
                    let quad_bounds = crate::bounds(
                        bounds.origin + crate::point(px(50.), px(0.)),
                        crate::size(px(40.), px(40.)),
                    );
                    window.with_background_layer(LAYER_ID, bounds, 0.5, |window| {
                        window.paint_offscreen(
                            NESTED_ID,
                            surface_bounds,
                            surface_dirty,
                            |window| {
                                window.paint_quad(crate::fill(surface_bounds, rgb(0x112233)));
                            },
                        );
                        window.paint_quad(crate::fill(quad_bounds, rgb(color)));
                    });
                },
            )
            .size_full()
        }
    }

    fn layer_rendered(window: &Window) -> bool {
        window
            .rendered_frame
            .scene
            .offscreen_surfaces
            .iter()
            .find(|surface| surface.id == LAYER_ID)
            .expect("the layer's surface")
            .scene
            .is_some()
    }

    #[crate::test]
    fn unchanged_background_layer_reuses_its_texture(cx: &mut TestAppContext) {
        let (root, cx) = cx.add_window_view(|_, _| ReusedLayerRoot {
            color: 0x223344,
            surface_dirty: true,
        });
        cx.run_until_parked();
        present(cx);
        let draw = |cx: &mut VisualTestContext,
                    present: bool,
                    update: &dyn Fn(&mut ReusedLayerRoot)|
         -> bool {
            cx.update(|window, cx| {
                root.update(cx, |root, cx| {
                    update(root);
                    cx.notify();
                });
                let _ = window.draw(cx);
                let rendered = layer_rendered(window);
                if present {
                    window.present();
                }
                rendered
            })
        };
        // The layer was rendered with the surface's repaint, in the frame before.
        assert!(!draw(cx, true, &|root| root.surface_dirty = false));
        for _ in 0..3 {
            assert!(
                !draw(cx, true, &|_| {}),
                "an unchanged layer composites its texture"
            );
            cx.update(|window, _| {
                let mut live = Vec::new();
                window
                    .rendered_frame
                    .scene
                    .for_each_live_offscreen_surface(&mut |id| live.push(id));
                assert!(
                    live.contains(&NESTED_ID.background_layer()),
                    "the renderer keeps the texture of the surface's backgrounds, which the \
                     layer's next render composites"
                );
            });
        }
        assert!(
            draw(cx, true, &|root| root.color = 0x334455),
            "a changed background renders the layer"
        );
        assert!(!draw(cx, true, &|_| {}));
        assert!(
            draw(cx, true, &|root| root.surface_dirty = true),
            "a repainted surface in the layer renders the layer"
        );
        assert!(!draw(cx, true, &|root| root.surface_dirty = false));
        // A frame that renders the layer is replaced before it is presented: the next one
        // renders the layer from the same scene.
        assert!(draw(cx, false, &|root| root.color = 0x445566));
        assert!(
            draw(cx, true, &|_| {}),
            "an unpresented render carries into the next draw"
        );
        assert!(!draw(cx, true, &|_| {}));
        cx.update(|window, cx| {
            window.refresh();
            let _ = window.draw(cx);
            assert!(layer_rendered(window), "a full refresh renders the layer");
            window.present();
        });
    }

    const ANIMATED_SVG: &[u8] =
        br#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10"/></svg>"#;

    /// A sprite whose colour moves on each time its animation is asked, in a view of its own.
    struct AnimatedSprite {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        in_surface: bool,
    }

    impl Render for AnimatedSprite {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let (calls, in_surface) = (self.calls.clone(), self.in_surface);
            crate::canvas(
                |_, _, _| {},
                move |bounds, _, window, cx| {
                    let sprite = crate::bounds(bounds.origin, crate::size(px(10.), px(10.)));
                    let animation = crate::SpriteAnimation::new(move |_| {
                        let call = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        crate::SpriteAppearance {
                            color: crate::hsla((call % 10) as f32 / 10., 1., 0.5, 1.),
                            transformation: crate::TransformationMatrix::unit(),
                        }
                    });
                    let paint = |window: &mut Window| {
                        window
                            .paint_animated_svg(
                                sprite,
                                "animated.svg".into(),
                                Some(ANIMATED_SVG),
                                animation,
                                cx,
                            )
                            .unwrap()
                    };
                    if in_surface {
                        window.paint_offscreen(SURFACE_ID, bounds, true, |window| {
                            assert!(!paint(window), "a sprite in a surface cannot animate");
                        });
                    } else {
                        assert!(paint(window));
                    }
                },
            )
            .size_full()
        }
    }

    struct AnimatedSpriteRoot {
        sprite: Entity<AnimatedSprite>,
    }

    impl Render for AnimatedSpriteRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                AnyView::from(self.sprite.clone()).cached(StyleRefinement::default().size_full()),
            )
        }
    }

    fn sprite_color(window: &Window) -> crate::Hsla {
        window.rendered_frame.scene.monochrome_sprites[0].color
    }

    #[crate::test]
    fn animated_sprite_changes_when_presented_without_a_draw(cx: &mut TestAppContext) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (root, cx) = cx.add_window_view(|_, cx| AnimatedSpriteRoot {
            sprite: cx.new(|_| AnimatedSprite {
                calls: calls.clone(),
                in_surface: false,
            }),
        });
        cx.run_until_parked();
        present(cx);
        cx.update(|window, cx| {
            assert!(window.rendered_frame.scene.is_animated());
            assert!(window.animating.get());
            let before = sprite_color(window);
            window.present();
            let after = sprite_color(window);
            assert_ne!(before, after, "presenting again moves the animation on");
            assert_eq!(
                after.h,
                ((calls.load(std::sync::atomic::Ordering::SeqCst) - 1) % 10) as f32 / 10.
            );
            // A draw that replays the cached view keeps the sprite's animation.
            root.update(cx, |_, cx| cx.notify());
            let _ = window.draw(cx);
            window.present();
            assert!(window.rendered_frame.scene.is_animated());
            let before = sprite_color(window);
            window.present();
            assert_ne!(before, sprite_color(window));
        });
    }

    #[crate::test]
    fn animated_sprite_in_a_surface_is_painted_as_it_looks(cx: &mut TestAppContext) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (_, cx) = cx.add_window_view(|_, cx| AnimatedSpriteRoot {
            sprite: cx.new(|_| AnimatedSprite {
                calls: calls.clone(),
                in_surface: true,
            }),
        });
        cx.run_until_parked();
        present(cx);
        cx.update(|window, _| {
            assert!(!window.rendered_frame.scene.is_animated());
            assert!(!window.animating.get());
        });
    }

    #[crate::test]
    fn presenting_an_animated_frame_again_renders_no_surface(cx: &mut TestAppContext) {
        struct Both {
            sprite: Entity<AnimatedSprite>,
            content: Entity<SurfaceContent>,
        }
        impl Render for Both {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .flex()
                    .flex_row()
                    .child(
                        AnyView::from(self.content.clone()).cached_offscreen(
                            StyleRefinement::default().w_1_2().h_full(),
                            SURFACE_ID,
                        ),
                    )
                    .child(
                        AnyView::from(self.sprite.clone())
                            .cached(StyleRefinement::default().w_1_2().h_full()),
                    )
            }
        }
        let (_, cx) = cx.add_window_view(|_, cx| Both {
            sprite: cx.new(|_| AnimatedSprite {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                in_surface: false,
            }),
            content: cx.new(|_| SurfaceContent { clicks: 0 }),
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let _ = window.draw(cx);
            assert!(
                window
                    .rendered_frame
                    .scene
                    .offscreen_surfaces
                    .iter()
                    .any(|surface| surface.scene.is_some())
            );
            window.present();
            assert!(
                window
                    .rendered_frame
                    .scene
                    .offscreen_surfaces
                    .iter()
                    .all(|surface| surface.scene.is_none()),
                "a presented surface's texture holds its capture"
            );
        });
    }

    /// A background, and over it a surface whose opacity is the one `opacity` holds, in
    /// hundredths, until `until`.
    struct FadingSurface {
        opacity: Arc<std::sync::atomic::AtomicU32>,
        until: Arc<std::sync::Mutex<Option<std::time::Instant>>>,
    }

    const FADING_ID: OffscreenSurfaceId = OffscreenSurfaceId(321);

    impl Render for FadingSurface {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let (opacity, until) = (self.opacity.clone(), self.until.clone());
            crate::canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    window.paint_quad(crate::fill(bounds, rgb(0x102030)));
                    let animation = crate::OpacityAnimation::new(move |_| crate::OpacityFrame {
                        opacity: opacity.load(std::sync::atomic::Ordering::SeqCst) as f32 / 100.,
                        next_change: *until.lock().unwrap(),
                    });
                    let cursor = crate::bounds(bounds.origin, crate::size(px(8.), px(16.)));
                    assert!(window.paint_offscreen_animated(
                        FADING_ID,
                        cursor,
                        true,
                        animation,
                        |window| window.paint_quad(crate::fill(cursor, rgb(0xffffff))),
                    ));
                },
            )
            .size_full()
        }
    }

    #[crate::test]
    fn a_fading_surface_is_presented_without_a_draw_over_a_cached_frame(cx: &mut TestAppContext) {
        let opacity = Arc::new(std::sync::atomic::AtomicU32::new(100));
        let later = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let until = Arc::new(std::sync::Mutex::new(Some(later)));
        let (root, cx) = cx.add_window_view(|_, _| FadingSurface {
            opacity: opacity.clone(),
            until: until.clone(),
        });
        cx.run_until_parked();
        let fading = |window: &Window| {
            window
                .rendered_frame
                .scene
                .offscreen_surfaces
                .iter()
                .find(|surface| surface.id == FADING_ID)
                .cloned()
                .unwrap()
        };
        present(cx);
        cx.update(|window, cx| {
            assert!(window.animating.get());
            assert_eq!(window.next_animation_frame.get(), Some(later));
            assert_eq!(fading(window).opacity, 1.0);
            assert_eq!(
                window.rendered_frame.scene.quads.len(),
                1,
                "a frame presented once is left whole"
            );
            assert!(!crate::window::animation_frame_due(
                window.next_animation_frame.get(),
                std::time::Instant::now()
            ));
            assert!(crate::window::animation_frame_due(
                window.next_animation_frame.get(),
                later
            ));

            opacity.store(25, std::sync::atomic::Ordering::SeqCst);
            window.present();
            let scene = &window.rendered_frame.scene;
            assert_eq!(
                fading(window).opacity,
                0.25,
                "presenting applies the opacity"
            );
            assert!(
                scene.quads.is_empty(),
                "the background moved into the texture"
            );
            let below = &scene.offscreen_surfaces[0];
            assert_eq!(below.id, crate::window::BELOW_ANIMATIONS_SURFACE_ID);
            assert!(below.order < fading(window).order);
            assert!(
                below.scene.is_none(),
                "a presented frame composites what is below the fading surface from its texture"
            );

            // A draw paints the whole frame again, which its first present leaves whole.
            root.update(cx, |_, cx| cx.notify());
            let _ = window.draw(cx);
            window.present();
            assert_eq!(window.rendered_frame.scene.quads.len(), 1);
            assert_eq!(fading(window).opacity, 0.25);

            // A surface whose opacity stays as it is presents no more frames.
            *until.lock().unwrap() = None;
            window.present();
            assert!(!window.animating.get());
            assert_eq!(window.next_animation_frame.get(), None);
        });
    }

    #[crate::test]
    fn glyph_colour_keys_match_whatever_their_opacity(cx: &mut TestAppContext) {
        struct Keys;
        impl Render for Keys {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                crate::canvas(
                    |_, _, _| {},
                    |_, _, window, _| {
                        let key = crate::hsla(0.25, 0.75, 0.5, 1.0);
                        let animation = crate::ColorAnimation::new(|_| crate::black());
                        let (_, animated) =
                            window.with_color_animations(vec![(key, animation)], |window| {
                                assert!(window.color_animation_for(key).is_some());
                                assert!(window.color_animation_for(key.opacity(0.5)).is_some());
                                assert!(
                                    window.color_animation_for(key.opacity(0.0)).is_none(),
                                    "a hidden glyph does not animate"
                                );
                                assert!(
                                    window
                                        .color_animation_for(crate::hsla(0.5, 0.75, 0.5, 1.0))
                                        .is_none()
                                );
                            });
                        assert!(animated);
                        assert!(window.color_animation_for(key).is_none());
                    },
                )
                .size_full()
            }
        }
        let (_, cx) = cx.add_window_view(|_, _| Keys);
        cx.run_until_parked();
        present(cx);
    }

    #[crate::test]
    fn unpresented_offscreen_capture_carries_into_the_next_draw(cx: &mut TestAppContext) {
        let (root, cx) = cx.add_window_view(|_, cx| SurfaceRoot {
            content: cx.new(|_| SurfaceContent { clicks: 0 }),
            width: 300.,
        });
        cx.run_until_parked();
        present(cx);
        let content = root.read_with(cx, |root, _| root.content.clone());
        cx.update(|window, cx| {
            // A content change captures the surface, but the frame holding that capture is
            // replaced before it is presented, the way `dispatch_key_event` redraws a dirty
            // window ahead of a key event.
            content.update(cx, |content, cx| {
                content.clicks += 1;
                cx.notify();
            });
            let _ = window.draw(cx);
            assert!(surface_captured(window));
            root.update(cx, |_, cx| cx.notify());
            let _ = window.draw(cx);
            assert!(
                surface_captured(window),
                "a draw replacing an unpresented frame must carry its offscreen capture"
            );
            window.present();
            root.update(cx, |_, cx| cx.notify());
            let _ = window.draw(cx);
            assert!(
                !surface_captured(window),
                "once presented, unchanged frames composite the texture again"
            );
        });
    }

    #[crate::test]
    fn declined_frame_keeps_offscreen_capture_pending_until_presented(cx: &mut TestAppContext) {
        let (root, cx) = cx.add_window_view(|_, cx| SurfaceRoot {
            content: cx.new(|_| SurfaceContent { clicks: 0 }),
            width: 300.,
        });
        cx.run_until_parked();
        present(cx);
        let platform_window = cx.test_window(cx.window_handle());
        let content = root.read_with(cx, |root, _| root.content.clone());
        cx.update(|window, cx| {
            content.update(cx, |content, cx| {
                content.clicks += 1;
                cx.notify();
            });
            let _ = window.draw(cx);
            platform_window.0.lock().present_frames = false;
            window.present();
            assert!(window.needs_present.get());
            // More input and animation can replace even a declined frame repeatedly.
            for _ in 0..3 {
                root.update(cx, |_, cx| cx.notify());
                let _ = window.draw(cx);
                assert!(surface_captured(window));
                window.present();
                assert!(window.needs_present.get());
            }
            // A successful retry need not draw again to deliver the pending capture.
            platform_window.0.lock().present_frames = true;
            window.present();
            assert!(!window.needs_present.get());
            root.update(cx, |_, cx| cx.notify());
            let _ = window.draw(cx);
            assert!(!surface_captured(window));
        });
    }
}
