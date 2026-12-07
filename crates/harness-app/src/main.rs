#![forbid(unsafe_code)]

mod state;
mod view;
mod worker;

use rune::{AppSpec, Key, KeyEvent, Tx, Waker};
use state::AppState;

fn setup(s: &mut AppState, waker: Waker) {
    s.waker = Some(waker);
    worker::start_discovery(s);
}

fn poll(s: &mut AppState, _: f64, _: &mut Tx) -> bool {
    worker::drain_events(s)
}

fn on_key(s: &mut AppState, ev: &KeyEvent, _: &mut Tx) -> bool {
    match &ev.key {
        Key::Command('r') => {
            if s.auto_loop {
                s.auto_loop = false;
            } else if s.selected_root.is_some() {
                s.auto_loop = true;
                worker::step_campaign(s);
            }
            true
        }
        Key::Command('n') => {
            s.composer_open = !s.composer_open;
            true
        }
        Key::Command('d') => {
            worker::doctor_campaign(s);
            true
        }
        Key::Enter if ev.mods.cmd => {
            worker::step_campaign(s);
            true
        }
        _ => false,
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    rune::prewarm_gpu();
    rune::run(AppSpec::<AppState> {
        scenes: &[("default", |_| {})],
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        min_size: Some((1120.0, 700.0)),
        ..AppSpec::new(
            "Autoresearch Harness",
            (1440.0, 900.0),
            AppState::default,
            view::view,
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    #[test]
    fn shell_renders_and_exposes_primary_controls() {
        let mut rt = Runtime::new(
            AppState::default(),
            view::view,
            (1440.0, 900.0),
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("start-loop").is_some());
        assert!(rt.find("composer").is_some());
        assert!(rt.find("sidebar").is_some());
        assert!(rt.find("inspector").is_some());

        let (x, y) = rt.find("toggle-composer").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.composer_open);
        assert!(rt.find("composer").is_none());
    }
}
