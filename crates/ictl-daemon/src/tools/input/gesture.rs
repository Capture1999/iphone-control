//! Coordinate preparation, taps, touches, long presses, and swipes.

use super::super::*;
use crate::protocol::MAX_TAP_COUNT;

/// 一次滑动（[`Daemon::swipe`]）：从 `from` 用 `seconds` 秒移到 `to`；`hold` 秒大于 0 时先在起点按住再移动
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stroke {
    pub from: (f64, f64),
    pub to: (f64, f64),
    pub seconds: f64,
    pub hold: f64,
}

/// Off-lock HID gesture prepared under a brief `Inner` lock and executed on `Lane::Hid` without holding `Inner`.
pub(crate) enum PreparedHidOp {
    /// Already completed synchronously (e.g. `Touch::Prepare`, validation error, or route error).
    Immediate(Response),
    /// Phone appears locked or settling, or route is WDA: caller should run the synchronized fallback.
    FallbackSync,
    /// Ready to execute off `Inner` while holding `hid_lane` and `Gate::Pass`.
    Ready {
        handle: Option<Arc<tokio::sync::Mutex<HidSession>>>,
        action: OffLockHidAction,
        rotation: Option<Rotation>,
        success_text: String,
        is_touch_up: bool,
        is_touch_down: bool,
        /// For `Swipe` when `native && !watched`: whether swipe is predominantly vertical for post-swipe settle.
        post_swipe_vertical: Option<bool>,
    },
}

pub(crate) enum OffLockHidAction {
    Tap { x: f64, y: f64, count: u32 },
    TapSequence { points: Vec<(f64, f64)> },
    LongPress { x: f64, y: f64, seconds: f64 },
    Swipe { from: (f64, f64), to: (f64, f64), seconds: f64, hold: f64 },
    Touch { contact: bool, x: f64, y: f64 },
    Keys { keys: Vec<(u64, Vec<u64>)> },
}

impl OffLockHidAction {
    #[cfg(test)]
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Tap { .. } => "tap",
            Self::TapSequence { .. } => "tap_sequence",
            Self::LongPress { .. } => "long_press",
            Self::Swipe { .. } => "swipe",
            Self::Touch { .. } => "touch",
            Self::Keys { .. } => "keys",
        }
    }

    /// Executes the HID command against `handle` (or the test hook in unit tests) completely off `self.inner`.
    pub(crate) async fn execute(
        self,
        handle: Option<Arc<tokio::sync::Mutex<HidSession>>>,
        rotation: Option<Rotation>,
        #[cfg(test)] test_hook: Option<crate::core::TestHidLaneHook>,
    ) -> ictl_device::Result<()> {
        #[cfg(test)]
        if let Some(hook) = test_hook {
            return hook(self.label()).await;
        }
        let handle = handle.expect("production HID lane checked out HidSession handle");
        let mut h = handle.lock().await;
        if let Some(rot) = rotation {
            h.rotation = rot;
        }
        match self {
            Self::Tap { x, y, count } => {
                for i in 0..count {
                    if i > 0 {
                        tokio::time::sleep(Duration::from_millis(ictl_wda::MULTI_TAP_GAP_MS)).await;
                    }
                    h.tap(x, y).await?;
                }
                Ok(())
            }
            Self::TapSequence { points } => {
                for (i, (x, y)) in points.into_iter().enumerate() {
                    if i > 0 {
                        tokio::time::sleep(Duration::from_millis(ictl_wda::SEQUENCE_GAP_MS)).await;
                    }
                    h.tap(x, y).await?;
                }
                Ok(())
            }
            Self::LongPress { x, y, seconds } => h.long_press(x, y, seconds).await,
            Self::Swipe { from, to, seconds, hold } => {
                if hold > 0.0 {
                    h.held_drag(from, to, hold, seconds).await
                } else {
                    h.drag(from, to, seconds).await
                }
            }
            Self::Touch { contact, x, y } => Box::pin(h.touch(contact, x, y)).await,
            Self::Keys { keys } => Box::pin(h.type_usages(keys, Duration::from_millis(4))).await,
        }
    }
}

impl Daemon {
    /// Prepares a `Lane::Hid` pointer or key gesture under a brief `Inner` lock without invoking AX.
    /// Returns [`PreparedHidOp::Ready`] with an `Arc<Mutex<HidSession>>` so `dispatch` can drop `Inner` before
    /// sending the HID command; falls back to [`PreparedHidOp::FallbackSync`] on WDA or when the device is locked.
    pub(crate) async fn prepare_offlock_hid(
        &self,
        g: &mut Inner,
        req: &crate::protocol::Request,
        view: Option<&str>,
        watched: bool,
    ) -> PreparedHidOp {
        use crate::protocol::{Outcome, Request};
        let err_resp = |e: Error| e.response();

        // Check route first: WDA, Unavailable, and view-checked non-native paths stay on synchronized `Lane::Device`
        // so display-view resampling (`prepare_coordinates`) and WDA fallback semantics remain 100% identical.
        let native = match self.route(g) {
            Route::Wda { .. } | Route::Unavailable => return PreparedHidOp::FallbackSync,
            Route::Native => true,
            Route::Hid if view.is_none() || matches!(req, Request::Keys { .. }) => false,
            Route::Hid => return PreparedHidOp::FallbackSync,
        };

        #[cfg(test)]
        let has_test_hook = self.test_hid_lane.lock().unwrap_or_else(|p| p.into_inner()).is_some();
        #[cfg(not(test))]
        let has_test_hook = false;

        // Helper for view + unlocked rotation check on pointer start without touching AX.
        let prepare_pointer_start =
            async |g: &mut Inner, view: Option<&str>| -> Result<Option<Option<Rotation>>, Response> {
                let changed = || {
                    ictl_l10n::tr!(
                        "画面已变化或尺寸尚未确认，请在新画面上重试",
                        "The display changed or its geometry is unavailable. Retry on the new picture."
                    )
                    .to_owned()
                };
                if let Some(id) = view
                    && g.dev.display.as_ref().is_none_or(|v| v.id != id)
                {
                    return Err(Error::preflight(changed()).response());
                }
                if !native {
                    return Ok(Some(None));
                }
                let Some(pre_rot) = self.try_prepare_native_gesture_unlocked(g).await else {
                    return Ok(None); // locked/settling -> fall back to sync unlock
                };
                if !has_test_hook {
                    self.refresh_active_display(g).await;
                }
                let Some(id) = view else { return Ok(Some(pre_rot)) };
                let (rotation, _) = match pre_rot {
                    Some(r) => self.record_native_display(g, Some(r), true).await,
                    None => self.sample_display(g, true).await,
                };
                if g.dev.display.as_ref().is_none_or(|v| v.id != id) {
                    return Err(Error::preflight(changed()).response());
                }
                Ok(Some(rotation))
            };

        let resolve_rotation = async |g: &mut Inner, measured: Option<Rotation>| -> Result<Rotation, Response> {
            if let Some(r) = measured {
                return Ok(r);
            }
            if has_test_hook {
                return Ok(Rotation::Portrait);
            }
            self.hid_touch_rotation(g).await.map_err(|e| err_resp(Error::preflight(e)))
        };

        let checkout_hid = async |g: &mut Inner,
                                  reuse_only_first: bool|
               -> Result<Option<Arc<tokio::sync::Mutex<HidSession>>>, Response> {
            if has_test_hook {
                return Ok(None);
            }
            if reuse_only_first && let Some(h) = g.session.tunnel.as_ref().and_then(Tunnel::open_hid_handle) {
                return Ok(Some(h));
            }
            self.hid_handle(g)
                .await
                .map(Some)
                .map_err(|e| Error::action(Delivery::NotSent, FailureStage::Connect, e).response())
        };

        match *req {
            Request::Tap { x, y, count } => {
                if !(1..=MAX_TAP_COUNT).contains(&count) {
                    return PreparedHidOp::Immediate(
                        Error::preflight(ictl_l10n::trf!(
                            "count 要是 1 到 {MAX_TAP_COUNT} 的整数",
                            "count must be a whole number from 1 to {MAX_TAP_COUNT}"
                        ))
                        .response(),
                    );
                }
                let measured = match prepare_pointer_start(g, view).await {
                    Ok(Some(r)) => r,
                    Ok(None) => return PreparedHidOp::FallbackSync,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let rot = match resolve_rotation(g, measured).await {
                    Ok(r) => r,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let handle = match checkout_hid(g, false).await {
                    Ok(h) => h,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let pos = format!("({},{})", fmt_g(x), fmt_g(y));
                let times =
                    if count > 1 { ictl_l10n::trf!(",连点 {count} 下", ", {count} times") } else { String::new() };
                let success_text = if native {
                    ictl_l10n::trf!("已点击 {pos}{times}", "Tapped {pos}{times}")
                } else {
                    ictl_l10n::trf!("已点击 {pos}{times}(经 HID)", "Tapped {pos}{times} (via HID)")
                };
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::Tap { x, y, count },
                    rotation: Some(rot),
                    success_text,
                    is_touch_up: false,
                    is_touch_down: false,
                    post_swipe_vertical: None,
                }
            }
            Request::TapSequence { ref points } => {
                if points.is_empty() || points.len() > crate::protocol::MAX_SEQUENCE_POINTS {
                    return PreparedHidOp::Immediate(Response::error(ictl_l10n::trf!(
                        "一个手势要点 1 到 {} 个点",
                        "a gesture takes 1 to {} points",
                        crate::protocol::MAX_SEQUENCE_POINTS
                    )));
                }
                let measured = match prepare_pointer_start(g, None).await {
                    Ok(Some(r)) => r,
                    Ok(None) => return PreparedHidOp::FallbackSync,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let rot = match resolve_rotation(g, measured).await {
                    Ok(r) => r,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let handle = match checkout_hid(g, false).await {
                    Ok(h) => h,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let n = points.len();
                let list: Vec<String> = points.iter().map(|(x, y)| format!("({},{})", fmt_g(*x), fmt_g(*y))).collect();
                let list = list.join(" ");
                let success_text = if native {
                    ictl_l10n::trf!("依次点了 {n} 个点:{list}", "Tapped {n} points: {list}")
                } else {
                    ictl_l10n::trf!("依次点了 {n} 个点(经 HID):{list}", "Tapped {n} points (via HID): {list}")
                };
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::TapSequence { points: points.clone() },
                    rotation: Some(rot),
                    success_text,
                    is_touch_up: false,
                    is_touch_down: false,
                    post_swipe_vertical: None,
                }
            }
            Request::LongPress { x, y, seconds } => {
                let measured = match prepare_pointer_start(g, view).await {
                    Ok(Some(r)) => r,
                    Ok(None) => return PreparedHidOp::FallbackSync,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let rot = match resolve_rotation(g, measured).await {
                    Ok(r) => r,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let handle = match checkout_hid(g, false).await {
                    Ok(h) => h,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let (px, py, s) = (fmt_g(x), fmt_g(y), fmt_g(seconds));
                let success_text = if native {
                    ictl_l10n::trf!("已长按 ({px},{py}) {s} 秒", "Long-pressed ({px},{py}) for {s} s")
                } else {
                    ictl_l10n::trf!("已长按 ({px},{py}) {s} 秒(经 HID)", "Long-pressed ({px},{py}) for {s} s (via HID)")
                };
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::LongPress { x, y, seconds },
                    rotation: Some(rot),
                    success_text,
                    is_touch_up: false,
                    is_touch_down: false,
                    post_swipe_vertical: None,
                }
            }
            Request::Swipe { from, to, seconds, hold } => {
                let measured = match prepare_pointer_start(g, view).await {
                    Ok(Some(r)) => r,
                    Ok(None) => return PreparedHidOp::FallbackSync,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let rot = match resolve_rotation(g, measured).await {
                    Ok(r) => r,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let handle = match checkout_hid(g, false).await {
                    Ok(h) => h,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let mut desc = format!("({},{}) → ({},{})", fmt_g(from.0), fmt_g(from.1), fmt_g(to.0), fmt_g(to.1));
                if hold > 0.0 {
                    desc = ictl_l10n::trf!("{desc},先按住 {} 秒", "{desc}, held {} s first", fmt_g(hold));
                }
                let success_text = if native {
                    ictl_l10n::trf!("已滑动 {desc}", "Swiped {desc}")
                } else {
                    ictl_l10n::trf!("已滑动 {desc}(经 HID)", "Swiped {desc} (via HID)")
                };
                let vertical = (to.1 - from.1).abs() >= (to.0 - from.0).abs();
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::Swipe { from, to, seconds, hold },
                    rotation: Some(rot),
                    success_text,
                    is_touch_up: false,
                    is_touch_down: false,
                    post_swipe_vertical: (native && !watched && !has_test_hook).then_some(vertical),
                }
            }
            Request::Touch { phase, x, y } => {
                if phase == TouchPhase::Prepare {
                    let res = if has_test_hook { Ok(()) } else { self.hid_handle(g).await.map(|_| ()) };
                    return PreparedHidOp::Immediate(match res {
                        Ok(()) => {
                            g.session.hid.used = Some(Instant::now());
                            Response::text_with("", Outcome::default())
                        }
                        Err(e) => Response::error(e),
                    });
                }
                let rot = if phase == TouchPhase::Down {
                    let measured = match prepare_pointer_start(g, view).await {
                        Ok(Some(r)) => r,
                        Ok(None) => return PreparedHidOp::FallbackSync,
                        Err(resp) => return PreparedHidOp::Immediate(resp),
                    };
                    let r = match resolve_rotation(g, measured).await {
                        Ok(r) => r,
                        Err(resp) => return PreparedHidOp::Immediate(resp),
                    };
                    g.session.hid.touch_rotation = Some(r);
                    g.session.hid.touch_device_id = g.conn.device().map(ictl_device::Device::device_id);
                    r
                } else {
                    if let Some(id) = view
                        && g.dev.display.as_ref().is_none_or(|v| v.id != id)
                    {
                        return PreparedHidOp::Immediate(Response::error(ictl_l10n::tr!(
                            "画面已变化或尺寸尚未确认，请在新画面上重试",
                            "The display changed or its geometry is unavailable. Retry on the new picture."
                        )));
                    }
                    let Some(rot) = g.session.hid.touch_rotation else {
                        return PreparedHidOp::Immediate(Response::error(ictl_l10n::tr!(
                            "没有按下的手指,先发 down",
                            "No finger is down; send down first"
                        )));
                    };
                    if g.session.hid.touch_device_id != g.conn.device().map(ictl_device::Device::device_id) {
                        g.session.hid.touch_rotation = None;
                        g.session.hid.touch_device_id = None;
                        return PreparedHidOp::Immediate(Response::error(ictl_l10n::tr!(
                            "连接已变化，请重新按下",
                            "Connection changed; touch down again"
                        )));
                    }
                    rot
                };
                let handle = match checkout_hid(g, true).await {
                    Ok(h) => h,
                    Err(resp) => {
                        g.session.hid.touch_rotation = None;
                        let message = match resp {
                            Response::Error { message, .. } => message,
                            _ => String::new(),
                        };
                        return PreparedHidOp::Immediate(Response::Error {
                            message,
                            retry_as_gesture: phase == TouchPhase::Down,
                            failure: None,
                        });
                    }
                };
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::Touch { contact: phase != TouchPhase::Up, x, y },
                    rotation: Some(rot),
                    success_text: String::new(),
                    is_touch_up: phase == TouchPhase::Up,
                    is_touch_down: phase == TouchPhase::Down,
                    post_swipe_vertical: None,
                }
            }
            Request::Keys { ref keys } => {
                if !self.after_wda(g).has_hid() {
                    return PreparedHidOp::Immediate(
                        Error::preflight(ictl_l10n::tr!(
                            "实时按键需要 iOS 27 或更高版本",
                            "Live key presses need iOS 27 or later"
                        ))
                        .response(),
                    );
                }
                let handle = match checkout_hid(g, true).await {
                    Ok(h) => h,
                    Err(resp) => return PreparedHidOp::Immediate(resp),
                };
                let mapped = keys.iter().map(|k| (k.key, k.modifiers.clone())).collect();
                PreparedHidOp::Ready {
                    handle,
                    action: OffLockHidAction::Keys { keys: mapped },
                    rotation: None,
                    success_text: String::new(),
                    is_touch_up: false,
                    is_touch_down: false,
                    post_swipe_vertical: None,
                }
            }
            _ => PreparedHidOp::FallbackSync,
        }
    }

    /// A stale pointer must neither unlock nor act on a new display. Unlock can itself
    /// rotate the foreground app, so take the final measurement after it completes.
    pub(in crate::tools) async fn prepare_coordinates(
        &self,
        g: &mut Inner,
        view: Option<&str>,
        start: bool,
    ) -> crate::error::Result<Option<Rotation>> {
        let changed = || {
            ictl_l10n::tr!(
                "画面已变化或尺寸尚未确认，请在新画面上重试",
                "The display changed or its geometry is unavailable. Retry on the new picture."
            )
            .to_owned()
        };
        if let Some(id) = view
            && g.dev.display.as_ref().is_none_or(|v| v.id != id)
        {
            return Err(changed().into());
        }
        // Move and Up use the finger's orientation from Down. A known display change
        // has already invalidated the token and released that finger in update_display.
        if !start {
            return Ok(None);
        }
        if matches!(self.route(g), Route::Native) {
            let pre_rot = self.prepare_native_gesture(g).await?;
            self.refresh_active_display(g).await;
            let Some(id) = view else { return Ok(pre_rot) };
            let (rotation, _) = match pre_rot {
                Some(r) => self.record_native_display(g, Some(r), true).await,
                None => self.sample_display(g, true).await,
            };
            if g.dev.display.as_ref().is_none_or(|v| v.id != id) {
                return Err(changed().into());
            }
            return Ok(rotation);
        }
        self.ensure_unlocked(g).await?;
        let Some(id) = view else { return Ok(None) };
        let (rotation, _) = self.sample_display(g, true).await;
        if g.dev.display.as_ref().is_none_or(|v| v.id != id) {
            return Err(changed().into());
        }
        Ok(rotation)
    }

    /// 点击 `count` 下（1 = 普通点击）。连点时 WDA 发一个手势（[`WdaClient::multi_tap`]），HID 在同一个会话里连发
    /// 需要消费 [`ictl_tasks::SensitivePermit`]（`A6-a`）。
    pub(crate) async fn tap(
        &self,
        g: &mut Inner,
        x: f64,
        y: f64,
        count: u32,
        view: Option<&str>,
        _permit: ictl_tasks::SensitivePermit,
    ) -> crate::error::Result<String> {
        if !(1..=MAX_TAP_COUNT).contains(&count) {
            return Err(Error::preflight(ictl_l10n::trf!(
                "count 要是 1 到 {MAX_TAP_COUNT} 的整数",
                "count must be a whole number from 1 to {MAX_TAP_COUNT}"
            )));
        }
        let measured = self.prepare_coordinates(g, view, true).await.map_err(Error::preflight)?;
        let pos = format!("({},{})", fmt_g(x), fmt_g(y));
        let times = if count > 1 { ictl_l10n::trf!(",连点 {count} 下", ", {count} times") } else { String::new() };
        let native = match self.route(g) {
            Route::Wda { client: w, then } => {
                // 只有连不上才退到 HID；超时说明请求已发出，再用 HID 做一遍可能点两次
                let r = if count > 1 { w.multi_tap(x, y, count).await } else { w.tap(x, y).await };
                match r {
                    Ok(()) => return Ok(ictl_l10n::trf!("已点击 {pos}{times}", "Tapped {pos}{times}")),
                    Err(WdaError::Unavailable(_)) if view.is_none() && then.has_hid() => then == After::Native,
                    Err(e) => return Err(Error::wda_input(e)),
                }
            }
            // natively HID is the way, not a fallback: the page's view was checked above as through WDA
            Route::Native => true,
            Route::Hid if view.is_none() => false,
            Route::Hid | Route::Unavailable => {
                return Err(Error::preflight(wda_down(&g.conn.state, g.conn.info.as_ref())));
            }
        };
        self.hid_do_rotated(g, measured, move |h| {
            Box::pin(async move {
                for i in 0..count {
                    if i > 0 {
                        tokio::time::sleep(Duration::from_millis(ictl_wda::MULTI_TAP_GAP_MS)).await;
                    }
                    h.tap(x, y).await?;
                }
                Ok(())
            })
        })
        .await?;
        if native {
            return Ok(ictl_l10n::trf!("已点击 {pos}{times}", "Tapped {pos}{times}"));
        }
        Ok(ictl_l10n::trf!("已点击 {pos}{times}(经 HID)", "Tapped {pos}{times} (via HID)"))
    }

    /// 依次点几个点（`iphone_batch` 的 `one_gesture`）：WDA 发一个手势（[`WdaClient::tap_sequence`]），HID 在同一个会话里连发。
    /// 和 [`Self::tap`] 一样只有连不上 WDA 才退到 HID；需要消费 [`ictl_tasks::SensitivePermit`]（`A6-a`）。
    pub(crate) async fn tap_sequence(
        &self,
        g: &mut Inner,
        points: &[(f64, f64)],
        _permit: ictl_tasks::SensitivePermit,
    ) -> crate::error::Result<String> {
        if points.is_empty() || points.len() > crate::protocol::MAX_SEQUENCE_POINTS {
            return Err(ictl_l10n::trf!(
                "一个手势要点 1 到 {} 个点",
                "a gesture takes 1 to {} points",
                crate::protocol::MAX_SEQUENCE_POINTS
            )
            .into());
        }
        let measured = self.prepare_coordinates(g, None, true).await?;
        let n = points.len();
        let list: Vec<String> = points.iter().map(|(x, y)| format!("({},{})", fmt_g(*x), fmt_g(*y))).collect();
        let list = list.join(" ");
        let native = match self.route(g) {
            Route::Wda { client: w, then } => match w.tap_sequence(points).await {
                Ok(()) => {
                    return Ok(ictl_l10n::trf!(
                        "在一个手势里依次点了 {n} 个点:{list}",
                        "Tapped {n} points in one gesture: {list}"
                    ));
                }
                Err(WdaError::Unavailable(_)) if then.has_hid() => then == After::Native,
                Err(e) => return Err(e.into()),
            },
            Route::Native => true,
            Route::Hid => false,
            Route::Unavailable => return Err(wda_down(&g.conn.state, g.conn.info.as_ref()).into()),
        };
        let pts = points.to_vec();
        self.hid_do_rotated(g, measured, move |h| {
            Box::pin(async move {
                for (i, (x, y)) in pts.into_iter().enumerate() {
                    if i > 0 {
                        tokio::time::sleep(Duration::from_millis(ictl_wda::SEQUENCE_GAP_MS)).await;
                    }
                    h.tap(x, y).await?;
                }
                Ok(())
            })
        })
        .await?;
        if native {
            return Ok(ictl_l10n::trf!("依次点了 {n} 个点:{list}", "Tapped {n} points: {list}"));
        }
        Ok(ictl_l10n::trf!("依次点了 {n} 个点(经 HID):{list}", "Tapped {n} points (via HID): {list}"))
    }

    /// Follow the viewer pointer with one HID report per call. The first event prepares the device.
    /// Later events reuse the open HID session and reject a change in display orientation.
    /// Consumes a sealed [`ictl_tasks::SensitivePermit`] (`A6-a`).
    pub(crate) async fn touch(
        &self,
        g: &mut Inner,
        phase: TouchPhase,
        x: f64,
        y: f64,
        view: Option<&str>,
        _permit: ictl_tasks::SensitivePermit,
    ) -> Result<(), Response> {
        if phase == TouchPhase::Prepare {
            self.hid(g).await.map_err(Response::error)?;
            g.session.hid.used = Some(Instant::now());
            return Ok(());
        }
        let measured = self.prepare_coordinates(g, view, phase == TouchPhase::Down).await.map_err(Response::error)?;
        if phase == TouchPhase::Down {
            let rotation = if let Some(rotation) = measured {
                rotation
            } else {
                // Clients without a view id can use the HID fallback.
                let wda_or_after = match self.route(g) {
                    Route::Wda { client: wda, then } => match wda.rotation().await.ok() {
                        Some(r) => Ok(r),
                        None => Err(then),
                    },
                    Route::Native => Err(After::Native),
                    Route::Hid => Err(After::Hid),
                    Route::Unavailable => Err(After::None),
                };
                match wda_or_after {
                    Ok(r) => {
                        self.observe_rotation(g, r, crate::core::RotationSource::Wda).await;
                        r
                    }
                    // no HID fallback below iOS 27: as `send_touch` says it, so the page sends the whole gesture
                    Err(After::None) => {
                        return Err(Response::Error {
                            message: wda_down(&g.conn.state, g.conn.info.as_ref()),
                            retry_as_gesture: true,
                            failure: None,
                        });
                    }
                    Err(After::Native | After::Hid) => self.hid_touch_rotation(g).await.map_err(Response::error)?,
                }
            };
            g.session.hid.touch_rotation = Some(rotation);
            g.session.hid.touch_device_id = g.conn.device().map(ictl_device::Device::device_id);
        }
        self.send_touch(g, phase, x, y).await
    }

    /// Keys from the user's own keyboard ([`crate::protocol::Request::Keys`]). On purpose without `ensure_unlocked`:
    /// this is how someone types the passcode on the lock screen from a mirroring window
    pub(crate) async fn keys(&self, g: &mut Inner, keys: Vec<crate::protocol::KeyChord>) -> crate::error::Result<()> {
        // said here, as `hid` would say that WDA is down, also when it is up
        if !self.after_wda(g).has_hid() {
            return Err(Error::preflight(ictl_l10n::tr!(
                "实时按键需要 iOS 27 或更高版本",
                "Live key presses need iOS 27 or later"
            )));
        }
        let keys = keys.into_iter().map(|k| (k.key, k.modifiers)).collect();
        // As in `send_touch`, an open session is used as it is: `hid` first asks for the screen size, through WDA an HTTP
        // request for every key, and keys need no geometry.
        let handle = match g.session.tunnel.as_ref().and_then(Tunnel::open_hid_handle) {
            Some(h) => h,
            None => self.hid_handle(g).await.map_err(|e| Error::action(Delivery::NotSent, FailureStage::Connect, e))?,
        };
        let r = {
            let mut h = handle.lock().await;
            Box::pin(h.type_usages(keys, Duration::from_millis(4))).await
        };
        self.hid_done(g, r).await
    }

    pub(in crate::tools) async fn send_touch(
        &self,
        g: &mut Inner,
        phase: TouchPhase,
        x: f64,
        y: f64,
    ) -> Result<(), Response> {
        let Some(rot) = g.session.hid.touch_rotation else {
            return Err(Response::error(ictl_l10n::tr!(
                "没有按下的手指,先发 down",
                "No finger is down; send down first"
            )));
        };
        if g.session.hid.touch_device_id != g.conn.device().map(ictl_device::Device::device_id) {
            g.session.hid.touch_rotation = None;
            g.session.hid.touch_device_id = None;
            return Err(Response::error(ictl_l10n::tr!(
                "连接已变化，请重新按下",
                "Connection changed; touch down again"
            )));
        }
        let contact = phase != TouchPhase::Up;
        // Reuse the open session without another WDA screen-size lookup on every move.
        let handle = match g.session.tunnel.as_ref().and_then(Tunnel::open_hid_handle) {
            Some(h) => h,
            None => match self.hid_handle(g).await {
                Ok(h) => h,
                Err(message) => {
                    g.session.hid.touch_rotation = None;
                    return Err(Response::Error {
                        message: message.into(),
                        retry_as_gesture: phase == TouchPhase::Down,
                        failure: None,
                    });
                }
            },
        };
        let result = {
            let mut h = handle.lock().await;
            h.rotation = rot;
            Box::pin(h.touch(contact, x, y)).await
        };
        g.session.hid.used = Some(Instant::now());
        match result {
            // the finger is up once that was sent, not before: an up refused below leaves it down, to be lifted
            Ok(()) if !contact => g.session.hid.touch_rotation = None,
            Ok(()) => {}
            // refused before anything was sent (a point that isn't a number, an unknown screen size): the tunnel and
            // its sessions are fine; a finger that is down stays where it was
            Err(e @ ictl_device::DeviceError::InvalidInput(_)) => {
                if phase == TouchPhase::Down {
                    g.session.hid.touch_rotation = None;
                }
                return Err(Response::error(e.to_string()).with_failure(Delivery::NotSent, FailureStage::Preflight));
            }
            Err(e) => {
                // A failed write may still have reached the phone.
                g.session.hid.touch_rotation = None;
                self.drop_tunnel(g).await;
                return Err(Response::error(ictl_l10n::trf!("HID 命令失败: {e}", "HID command failed: {e}")));
            }
        }
        Ok(())
    }

    /// Long-press at `(x, y)` for `seconds`. Consumes a sealed [`ictl_tasks::SensitivePermit`] (`A6-a`).
    pub(crate) async fn long_press(
        &self,
        g: &mut Inner,
        x: f64,
        y: f64,
        seconds: f64,
        view: Option<&str>,
        _permit: ictl_tasks::SensitivePermit,
    ) -> crate::error::Result<String> {
        let measured = self.prepare_coordinates(g, view, true).await.map_err(Error::preflight)?;
        let (px, py, s) = (fmt_g(x), fmt_g(y), fmt_g(seconds));
        // as for a tap: without WDA (or when it can't be reached) by HID where the phone has it, unless the point was
        // measured on the page's view through WDA
        let native = match self.route(g) {
            Route::Wda { client: w, then } => match w.touch_and_hold(x, y, seconds).await {
                Ok(()) => {
                    return Ok(ictl_l10n::trf!("已长按 ({px},{py}) {s} 秒", "Long-pressed ({px},{py}) for {s} s"));
                }
                Err(WdaError::Unavailable(_)) if view.is_none() && then.has_hid() => then == After::Native,
                Err(e) => return Err(Error::wda_input(e)),
            },
            Route::Native => true,
            Route::Hid if view.is_none() => false,
            Route::Hid | Route::Unavailable => {
                return Err(Error::preflight(wda_down(&g.conn.state, g.conn.info.as_ref())));
            }
        };
        Box::pin(self.native_long_press_with_rotation(g, x, y, seconds, measured)).await?;
        // said like the other gestures when HID stood in for WDA (natively it is the way, not a fallback)
        if !native {
            return Ok(ictl_l10n::trf!(
                "已长按 ({px},{py}) {s} 秒(经 HID)",
                "Long-pressed ({px},{py}) for {s} s (via HID)"
            ));
        }
        Ok(ictl_l10n::trf!("已长按 ({px},{py}) {s} 秒", "Long-pressed ({px},{py}) for {s} s"))
    }

    /// Performs a coordinate swipe/drag after consuming a sealed [`ictl_tasks::SensitivePermit`] (`A6-a`).
    pub(crate) async fn swipe(
        &self,
        g: &mut Inner,
        stroke: Stroke,
        view: Option<&str>,
        watched: bool,
        _permit: ictl_tasks::SensitivePermit,
    ) -> crate::error::Result<String> {
        self.swipe_internal(g, stroke, view, watched).await
    }

    /// Internal scroll/swipe helper restricted to `crate::tools` (e.g. `search_scroll_with` inside `tap_element` /
    /// `scroll_collect`) so crate-level callers cannot bypass [`ictl_tasks::SensitivePermit`] on [`Self::swipe`].
    pub(in crate::tools) async fn swipe_internal(
        &self,
        g: &mut Inner,
        stroke: Stroke,
        view: Option<&str>,
        watched: bool,
    ) -> crate::error::Result<String> {
        let Stroke { from, to, seconds, hold } = stroke;
        let measured = self.prepare_coordinates(g, view, true).await.map_err(Error::preflight)?;
        let mut desc = format!("({},{}) → ({},{})", fmt_g(from.0), fmt_g(from.1), fmt_g(to.0), fmt_g(to.1));
        if hold > 0.0 {
            desc = ictl_l10n::trf!("{desc},先按住 {} 秒", "{desc}, held {} s first", fmt_g(hold));
        }
        let native = match self.route(g) {
            Route::Wda { client: w, then } => {
                match w.swipe_into_polling(from, to, (hold * 1000.0) as u64, (seconds * 1000.0) as u64).await {
                    // 滑动请求不等惯性滚动（等的话设置不对能卡十几秒），这里等列表停下再返回：
                    // 列表还在滚时下一次点击只会让它停住，点不到东西
                    // someone watches the screen ([`crate::protocol::WATCHED`]): they see when it stops
                    Ok(()) if watched => {
                        w.end_polling().await;
                        g.cache.swiped_tree = None;
                        g.cache.swiped_snap = None;
                        return Ok(ictl_l10n::trf!("已滑动 {desc}", "Swiped {desc}"));
                    }
                    Ok(()) => {
                        let vertical = (to.1 - from.1).abs() >= (to.0 - from.0).abs();
                        let (note, tree) = wait_scrolled(w, vertical).await;
                        g.cache.swiped_tree = tree.map(|(t, still)| crate::core::Swiped::now(t, still));
                        g.cache.swiped_snap = None;
                        return Ok(ictl_l10n::trf!("已滑动 {desc}{note}", "Swiped {desc}{note}"));
                    }
                    Err(WdaError::Unavailable(_)) if view.is_none() && then.has_hid() => then == After::Native,
                    Err(e) => return Err(Error::wda_input(e)),
                }
            }
            Route::Native => true,
            Route::Hid if view.is_none() => false,
            Route::Hid | Route::Unavailable => {
                return Err(Error::preflight(wda_down(&g.conn.state, g.conn.info.as_ref())));
            }
        };
        self.hid_do_rotated(g, measured, move |h| {
            Box::pin(async move {
                if hold > 0.0 { h.held_drag(from, to, hold, seconds).await } else { h.drag(from, to, seconds).await }
            })
        })
        .await?;
        if !native {
            return Ok(ictl_l10n::trf!("已滑动 {desc}(经 HID)", "Swiped {desc} (via HID)"));
        }
        // as through WDA: a list still scrolling only stops at the next tap; someone watching sees when it stops
        g.cache.swiped_tree = None;
        g.cache.swiped_snap = None;
        let note = if watched {
            String::new()
        } else {
            let vertical = (to.1 - from.1).abs() >= (to.0 - from.0).abs();
            let (note, snap) = Box::pin(self.native_scrolled(g, vertical)).await;
            g.cache.swiped_snap = snap.map(|(s, still)| crate::core::Swiped::now(s, still));
            note
        };
        Ok(ictl_l10n::trf!("已滑动 {desc}{note}", "Swiped {desc}{note}"))
    }
}

/// 滑动后等列表停下（最多 [`SCROLL_SETTLE`]）：沿滑动方向的位置连续两次差不超过 [`STILL_TOLERANCE`]。
/// 没停下返回提醒；元素很少（游戏、地图）看不出来，不等。
/// 同时返回停下时读到的树，紧接着的 settle（then=…）从它开始比较，少读一次（[`Daemon::settle`]）。
/// 调用前已在轮询模式（[`WdaClient::swipe_into_polling`]）
/// Also returns the last read, with whether two reads agreed it stood still (a screen with few elements isn't waited
/// for: its one read comes back unconfirmed)
async fn wait_scrolled(w: &mut WdaClient<DeviceTransport>, vertical: bool) -> (String, Option<(Tree, bool)>) {
    let t0 = Instant::now();
    // (stopped, confirmed by two reads, the last read)
    let r: Result<(bool, bool, Tree), WdaError> = async {
        let view = w.view().await?;
        let mut prev = w.tree_with_view(view).await?;
        if prev.elements.len() < VISUAL_SETTLE_BELOW {
            return Ok((true, false, prev));
        }
        while t0.elapsed() < SCROLL_SETTLE {
            tokio::time::sleep(Duration::from_millis(30)).await;
            let cur = w.tree_with_view(view).await?;
            if cur.still_along(&prev, vertical, STILL_TOLERANCE) {
                return Ok((true, true, cur));
            }
            prev = cur;
        }
        Ok((false, false, prev))
    }
    .await;
    w.end_polling().await;
    match r {
        Ok((true, still, tree)) => (String::new(), Some((tree, still))),
        Ok((false, _, _)) => (
            ictl_l10n::trf!(
                "({:.1} 秒后列表还在动,可能还在滚动)",
                " (the list was still moving after {:.1} s, it may still be scrolling)",
                SCROLL_SETTLE.as_secs_f64()
            ),
            None,
        ),
        Err(_) => (String::new(), None),
    }
}
