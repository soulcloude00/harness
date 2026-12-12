//! `arh`'s interactive terminal UI: a streaming coding-agent chat in the spirit of Claude Code
//! and OpenCode, built on the harness core and flokr-derived glyphs.

mod app;
mod dusk;
mod find;
mod home;
mod input;
mod markdown;
mod menu;
mod swarm;
mod theme;
mod transcript;
mod view;
mod worker;

use std::io::{self, Stdout};
use std::path::PathBuf;
use std::time::Duration;

use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event, KeyEventKind, KeyboardEnhancementFlags, MouseEventKind, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use harness_core::SessionLog;
use harness_tui::glyphs;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::agent_cli::{AgentArgs, ApprovalMode, EndpointArgs};
use crate::config;
use app::{App, new_session_file, recent_sessions};
use transcript::Notice;

pub struct TuiOptions {
    pub approve: Option<ApprovalMode>,
    pub resume: Option<PathBuf>,
    pub continue_last: bool,
    pub prompt: Option<String>,
}

pub fn run(endpoint: &EndpointArgs, agent: &AgentArgs, options: TuiOptions) -> Result<(), String> {
    use std::io::IsTerminal;
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        return Err("the interactive UI needs a terminal; use `arh -p \"task\"` in scripts".into());
    }
    let saved = config::load();
    let spec = endpoint.resolve(&saved)?;
    let profile = endpoint.profile(&spec)?;
    let root = agent.workspace()?;
    let mode = options
        .approve
        .or_else(|| saved.approve.as_deref().and_then(ApprovalMode::parse))
        .unwrap_or(ApprovalMode::Ask);
    let resume = options.resume.clone().or_else(|| {
        options
            .continue_last
            .then(|| recent_sessions(&root, 1).into_iter().next())
            .flatten()
            .map(|item| PathBuf::from(item.value))
    });
    let session_file = new_session_file(&root);
    let handles = worker::spawn(worker::Setup {
        spec: spec.clone(),
        profile: profile.clone(),
        agent: agent.clone(),
        root: root.clone(),
        mode,
        session: SessionLog::new(),
        session_file: session_file.clone(),
    })?;
    let mut app = App::new(spec, profile, root, session_file, handles, agent.clone());
    app.initialize(&saved.ui);
    let first_run = !saved.ui.onboarded
        && saved.endpoint.is_none()
        && resume.is_none()
        && options.prompt.is_none();
    if first_run {
        app.toggle_guide();
    }
    if let Some(warning) = app.spec.missing_key() {
        app.notice(Notice::Warn, warning);
    }
    if options.continue_last && resume.is_none() {
        app.notice(Notice::Info, "no saved session to continue; starting fresh");
    }
    if let Some(path) = &resume {
        app.resume(path);
    }
    if let Some(prompt) = options.prompt {
        app.editor.set(&prompt);
        app.on_key(crossterm::event::KeyEvent::from(
            crossterm::event::KeyCode::Enter,
        ));
    }

    let result = {
        let guard = TerminalGuard::enter().map_err(|e| format!("terminal: {e}"))?;
        app.mouse_capture = guard.mouse;
        let outcome = event_loop(&mut app, guard.mouse);
        drop(guard);
        outcome
    };
    if first_run && app.guide.is_none() && result.is_ok() {
        // A tour never sends a prompt or switches endpoints on its own.
        let mut current = config::load();
        current.ui.onboarded = true;
        let _ = config::save(&current);
    }
    // Running swarms stop with the session.
    for job in &app.swarms {
        job.cancel.cancel();
    }
    if app.running {
        app.interrupt();
    }
    let saved_to = app.session_file.clone();
    eprintln!(
        "{} {} · {}",
        glyphs::DONE,
        app.cost_text(),
        if saved_to.exists() {
            format!(
                "session {} · resume with `arh --continue`",
                saved_to.display()
            )
        } else {
            "nothing to save".into()
        }
    );
    result.map_err(|e| format!("terminal: {e}"))
}

/// Frame pacing: ~60 fps while anything animates or text is streaming in, otherwise redraw
/// only when an input or agent event changed something. Every frame is wrapped in a terminal
/// synchronized update so it lands atomically (no tearing or half-drawn rows).
fn event_loop(app: &mut App, mouse: bool) -> io::Result<()> {
    use crossterm::terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate};
    const FRAME: Duration = Duration::from_millis(16);
    const IDLE: Duration = Duration::from_millis(250);
    const LANDSCAPE: Duration = Duration::from_millis(125);
    let mut terminal: Terminal<CrosstermBackend<Stdout>> =
        Terminal::new(CrosstermBackend::new(io::stdout()))?;
    terminal.clear()?;
    let mut dirty = true;
    let mut last_frame = std::time::Instant::now();
    let mut captured = mouse;
    let mut was_animating = false;
    loop {
        dirty |= app.drain();
        // Apply the mouse setting live (from /settings).
        if app.mouse_capture != captured {
            if app.mouse_capture {
                execute!(io::stdout(), EnableMouseCapture)?;
            } else {
                execute!(io::stdout(), DisableMouseCapture)?;
            }
            captured = app.mouse_capture;
        }
        let scene = app.animate_home();
        let interval = if scene { LANDSCAPE } else { FRAME };
        let animating = app.tick() || scene;
        let due = last_frame.elapsed() >= interval;
        // One more frame after an animation ends, so its last state (a flash, a spinner)
        // never lingers on screen.
        let settled = was_animating && !animating;
        was_animating = animating;
        if dirty || settled || (animating && due) {
            execute!(io::stdout(), BeginSynchronizedUpdate)?;
            let drawn = terminal.draw(|frame| view::draw(frame, app, glyphs::now_ms()));
            execute!(io::stdout(), EndSynchronizedUpdate)?;
            drawn?;
            last_frame = std::time::Instant::now();
            dirty = false;
        }
        if app.quit {
            return Ok(());
        }
        let wait = if animating {
            interval.saturating_sub(last_frame.elapsed())
        } else {
            IDLE
        };
        if !event::poll(wait)? {
            continue;
        }
        // Handle everything already queued before the next frame (fast typing, paste).
        loop {
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => app.on_key(key),
                Event::Paste(text) => app.on_paste(&text),
                Event::Mouse(m) => {
                    // Motion without a button changes nothing; skip the redraw.
                    if matches!(m.kind, MouseEventKind::Moved) {
                        continue;
                    }
                    app.on_mouse(m);
                }
                _ => {}
            }
            // Resizes and anything else simply trigger a redraw.
            dirty = true;
            if app.quit || !event::poll(Duration::ZERO)? {
                break;
            }
        }
    }
}

/// Raw mode, alternate screen, bracketed paste, optional mouse wheel, and enhanced keys (so
/// shift+enter is distinguishable). Everything is undone on drop and on panic.
struct TerminalGuard {
    mouse: bool,
    enhanced: bool,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        // Mouse capture gives wheel scrolling but takes over text selection (hold shift/option
        // to select); ARH_MOUSE=0 turns it off.
        let mouse = std::env::var("ARH_MOUSE").map_or(true, |v| v != "0")
            && config::load().ui.mouse.unwrap_or(true);
        let enhanced = matches!(
            crossterm::terminal::supports_keyboard_enhancement(),
            Ok(true)
        );
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)?;
        if mouse {
            execute!(stdout, EnableMouseCapture)?;
        }
        if enhanced {
            execute!(
                stdout,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )?;
        }
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let thread = std::thread::current();
            let main = thread.name() == Some("main");
            let crash = crate::config::data_dir().join("crash.log");
            let _ = std::fs::create_dir_all(crate::config::data_dir());
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&crash)
            {
                use std::io::Write as _;
                let _ = writeln!(
                    file,
                    "[{}] arh {} panicked in thread {}: {info}",
                    harness_core::unix_now(),
                    env!("CARGO_PKG_VERSION"),
                    thread.name().unwrap_or("unnamed")
                );
            }
            // A background thread's panic must not tear down the screen: the UI keeps
            // running, and the failure surfaces through that thread's channel.
            if main {
                restore(mouse, enhanced);
                previous(info);
                eprintln!("(also saved to {})", crash.display());
            }
        }));
        Ok(Self { mouse, enhanced })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore(self.mouse, self.enhanced);
    }
}

fn restore(mouse: bool, enhanced: bool) {
    let mut stdout = io::stdout();
    if enhanced {
        let _ = execute!(stdout, PopKeyboardEnhancementFlags);
    }
    // Always release the mouse: the UI may have turned capture on after start.
    let _ = mouse;
    let _ = execute!(stdout, DisableMouseCapture);
    let _ = execute!(stdout, DisableBracketedPaste, LeaveAlternateScreen);
    let _ = disable_raw_mode();
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Mutex};

    use harness_core::{CancelToken, EndpointSpec, Event, EventKind, ToolCall, Usage};
    use ratatui::backend::TestBackend;

    use super::app::App;
    use super::worker::{Handles, Out};
    use crate::agent_cli::ApprovalMode;

    fn app() -> (App, std::sync::mpsc::Sender<Out>) {
        let (cmds, _cmd_rx) = channel();
        let (out_tx, out) = channel();
        // Keep the command receiver alive for the test's duration.
        std::mem::forget(_cmd_rx);
        let handles = Handles {
            cmds,
            out,
            cancel: CancelToken::new(),
            mode: Arc::new(Mutex::new(ApprovalMode::Ask)),
            steering: harness_core::Steering::new(),
        };
        let spec = EndpointSpec::resolve("demo", None, None, None, true).unwrap();
        let profile = spec.profile(None).unwrap();
        let root = std::env::temp_dir();
        let app = App::new(
            spec,
            profile,
            root.clone(),
            root.join("s.jsonl"),
            handles,
            crate::agent_cli::AgentArgs::default(),
        );
        // Tests must not depend on the developer's saved UI preferences.
        let mut app = app;
        app.tool_display = super::transcript::ToolDisplay::Full;
        app.animations = false;
        app.smooth = false;
        (app, out_tx)
    }

    fn screen(app: &mut App) -> String {
        at_size(app, 90, 32)
    }

    fn at_size(app: &mut App, width: u16, height: u16) -> String {
        let mut terminal = ratatui::Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal
            .draw(|frame| super::view::draw(frame, app, 0))
            .unwrap();
        let buffer = terminal.backend().buffer();
        (0..buffer.area.height)
            .map(|y| {
                (0..buffer.area.width)
                    .map(|x| buffer[(x, y)].symbol().to_string())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn event(kind: EventKind) -> Out {
        Out::Event(Box::new(Event {
            seq: 1,
            at: 0,
            kind,
        }))
    }

    #[test]
    fn tour_is_optional_and_only_inserts_drafts() {
        let (mut app, _tx) = app();
        app.on_key(KeyCode::F(1).into());
        for (w, h) in [(48, 18), (80, 24), (110, 40), (200, 60)] {
            let text = at_size(&mut app, w, h);
            assert!(
                text.contains("▀") && text.contains("1/3") && text.contains("Survey the repo"),
                "{text}"
            );
        }
        app.on_key(KeyCode::Tab.into());
        assert!(screen(&mut app).contains("Choose a model"));
        app.on_key(KeyCode::Enter.into());
        assert_eq!(app.editor.text(), "/endpoint");
        assert!(app.guide.is_none() && app.picker.is_none() && !app.running);
        app.editor.clear();
        app.command("welcome");
        app.on_key(KeyCode::Esc.into());
        assert!(screen(&mut app).contains("quick start"));
        app.toggle_guide();
        app.on_key(KeyCode::Char('h').into());
        assert!(app.guide.is_none());
        assert_eq!(app.editor.text(), "h");
        app.theme = super::theme::Theme::terminal();
        assert!(!screen(&mut app).contains("▀"));
    }

    #[test]
    fn wide_home_keeps_the_editor_in_place_and_has_real_file_actions() {
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        let (mut app, _tx) = app();
        app.files = ["Cargo.lock", "work notes.md", "README.md", "src/main.rs"]
            .map(String::from)
            .to_vec();
        let home = at_size(&mut app, 180, 60);
        let input = home
            .lines()
            .position(|line| line.contains("Ask anything"))
            .unwrap();
        let border = home.lines().nth(input - 1).unwrap();
        assert!(border.trim().chars().count() >= 160);
        assert!(home.contains("Quick actions") && home.contains("@README.md"));
        assert!(!home.contains("@Cargo.lock") && !home.contains("@work notes"));
        assert!(home.lines().position(|line| line.contains("▀")).unwrap() < 6);
        app.on_key(KeyCode::Tab.into());
        app.on_key(KeyCode::Right.into());
        app.on_key(KeyCode::Enter.into());
        assert_eq!(app.editor.text(), "@README.md ");
        assert!(!app.running);
        let draft = at_size(&mut app, 180, 60);
        assert!(draft.lines().nth(input).unwrap().contains("@README.md"));
        let file = app.home_rows.last().unwrap().area;
        app.on_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: file.x + 2,
            row: file.y,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(app.editor.text(), "@README.md @src/main.rs ");
        app.editor.clear();
        let small = at_size(&mut app, 64, 20);
        assert!(app.home_rows.is_empty() && !small.contains("Quick actions"));
    }

    #[test]
    fn theme_preview_is_temporary_and_preserves_the_draft() {
        use super::theme::{Scene, Theme};
        let (mut app, _tx) = app();
        app.editor.set("pending task");
        app.command("theme");
        for scene in Scene::ALL {
            assert_eq!(app.theme_preview().unwrap().scene, scene);
            for (w, h) in [(20, 8), (56, 14), (80, 24), (180, 60)] {
                let text = at_size(&mut app, w, h);
                assert!(text.contains(scene.name()), "{} {w}×{h}", scene.name());
                assert_eq!(text.contains("▀"), scene != Scene::Terminal && h >= 24);
            }
            assert_eq!(app.theme, Theme::default());
            app.on_key(KeyCode::Down.into());
        }
        app.on_paste("grove");
        assert_eq!(app.theme_preview().unwrap().scene, Scene::Grove);
        app.on_key(KeyCode::Esc.into());
        assert!(app.theme_preview().is_none());
        assert_eq!(app.theme, Theme::default());
        assert_eq!(app.editor.text(), "pending task");
    }

    #[test]
    fn reduced_motion_is_static_and_typing_pauses_the_scene() {
        let (mut app, _tx) = app();
        assert!(!app.animate_home());
        let mut terminal = ratatui::Terminal::new(TestBackend::new(90, 32)).unwrap();
        let mut frame_at = |app: &mut App, ms| {
            terminal
                .draw(|frame| super::view::draw(frame, app, ms))
                .unwrap();
            terminal.backend().buffer().clone()
        };
        assert_eq!(frame_at(&mut app, 0), frame_at(&mut app, 1250));
        app.animations = true;
        assert!(app.animate_home());
        assert_ne!(frame_at(&mut app, 0), frame_at(&mut app, 1250));
        let before = app.scene_time(1400);
        app.on_paste("a draft");
        assert!(!app.animate_home());
        assert_eq!(app.scene_time(5500), before);
        app.editor.clear();
        assert_eq!(app.scene_time(7100), before);
        assert_eq!(app.scene_time(7225), before + 125);
    }

    #[test]
    fn small_windows_keep_the_editor_and_selected_menu_row_visible() {
        let (mut app, _tx) = app();
        for (w, h) in [(20, 8), (32, 9), (50, 12), (80, 18), (140, 32)] {
            app.editor.set(&"多行文字 abc\n".repeat(16));
            app.editor.insert("last");
            let text = at_size(&mut app, w, h);
            assert!(text.contains("last"), "{w}×{h} {text}");
            app.editor.clear();
            app.on_paste("/");
            let text = at_size(&mut app, w, h);
            assert!(text.contains("› /help"), "{text}");
            app.on_key(KeyCode::Down.into());
            assert!(at_size(&mut app, w, h).contains("› /find"));
            app.editor.clear();
            app.completion = None;
            app.command("endpoint");
            let text = at_size(&mut app, w, h);
            assert!(text.contains("demo") && text.contains("esc"), "{text}");
            app.on_key(KeyCode::Home.into());
            assert!(at_size(&mut app, w, h).contains("› "));
            app.on_key(KeyCode::Esc.into());
        }
    }

    #[test]
    fn approval_owns_the_display_and_can_scroll_past_a_long_command() {
        let (mut app, tx) = app();
        app.command("endpoint");
        let (reply, answer) = channel();
        let command = format!("echo START {} END", "ab ".repeat(60));
        tx.send(Out::Approval {
            reply,
            call: ToolCall {
                name: "bash".into(),
                id: "x".into(),
                arguments: serde_json::json!({"command":command}),
            },
        })
        .unwrap();
        app.drain();
        for (w, h) in [(20, 8), (40, 10), (60, 15)] {
            app.approval_scroll = 0;
            let first = at_size(&mut app, w, h);
            assert!(
                first.contains("allow Bash?") && first.contains("y yes") && first.contains("START"),
                "{first}"
            );
            assert!(!first.contains("Endpoints"));
            for _ in 0..10 {
                app.on_key(KeyCode::PageDown.into());
            }
            let last = at_size(&mut app, w, h);
            assert!(last.contains(" END") || last.contains("END"), "{last}");
            assert!(
                last.contains("y yes") && last.contains("n "),
                "decision hidden: {last}"
            );
        }
        app.on_key(KeyCode::Char('n').into());
        assert_eq!(answer.try_recv().unwrap(), super::worker::Decision::Deny);
        assert_eq!(app.approval_scroll, 0);
        assert!(screen(&mut app).contains("Endpoints"));
    }

    #[test]
    fn scroll_anchor_and_find_survive_new_messages_and_a_resize() {
        let (mut app, _tx) = app();
        for i in 0..50 {
            let prefix = if i == 3 || i == 33 { "Needle" } else { "Line" };
            app.push(super::transcript::Block::Assistant(format!("{prefix} {i}")));
        }
        app.editor.set("draft");
        screen(&mut app);
        app.on_key(KeyCode::PageUp.into());
        screen(&mut app);
        let top = app.view_start;
        app.push(super::transcript::Block::Assistant("new text".into()));
        screen(&mut app);
        assert_eq!(app.view_start, top);
        let previous = app.scroll;
        app.on_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        app.on_paste("needle");
        let text = screen(&mut app);
        assert!(
            text.contains("2 / 2") && text.contains("Needle 33"),
            "{text}"
        );
        app.on_key(KeyCode::Up.into());
        let text = at_size(&mut app, 42, 12);
        assert!(
            text.contains("1 / 2") && text.contains("Needle 3"),
            "{text}"
        );
        app.on_key(KeyCode::Esc.into());
        assert_eq!(app.editor.text(), "draft");
        assert_eq!(app.scroll, previous);
        app.command("find missing");
        assert!(screen(&mut app).contains("No matches"));
        app.on_key(KeyCode::Tab.into());
        assert!(app.find.is_none());
    }

    #[test]
    fn key_commands_are_masked_even_when_wrapped() {
        let (mut app, _tx) = app();
        for lead in ["/key ", "  /key ", "/ key ", "/key\n"] {
            app.editor.set(&format!("{lead}{}", "private".repeat(4)));
            let text = at_size(&mut app, 23, 13);
            assert!(!text.contains("private"), "{text}");
        }
    }

    #[test]
    fn command_menu_scrolls_to_keep_the_selection_visible() {
        let (mut app, _tx) = app();
        let items: Vec<super::app::Item> = super::app::COMMANDS
            .iter()
            .map(|(name, detail)| super::app::Item {
                label: (*name).to_string(),
                detail: (*detail).to_string(),
                ..Default::default()
            })
            .collect();
        let last = items.len() - 1;
        app.completion = Some(super::app::Completion { items, selected: 0 });
        let text = screen(&mut app);
        assert!(text.contains("› /help"), "{text}");
        assert!(text.contains("more"), "{text}");
        // The last command is reachable and drawn when selected.
        app.completion.as_mut().unwrap().selected = last;
        let text = screen(&mut app);
        let name = super::app::COMMANDS[last].0;
        assert!(text.contains(&format!("› {name}")), "{text}");
        assert!(!text.contains("› /help"), "{text}");
        assert!(text.contains("↑"), "{text}");
    }

    #[test]
    fn renders_welcome_transcript_tool_cards_and_approvals() {
        let (mut app, tx) = app();
        let text = screen(&mut app);
        assert!(text.contains("◈ arh"));
        assert!(text.contains("Ask anything"));
        assert!(text.contains("approve: ask"));

        let call = ToolCall {
            id: "c1".into(),
            name: "edit_file".into(),
            arguments: serde_json::json!({
                "path": "src/a.rs", "old_string": "let x = 1;", "new_string": "let x = 2;"
            }),
        };
        tx.send(event(EventKind::ModelReply {
            request_id: "r".into(),
            text: "I'll **fix** it.".into(),
            usage: Usage::default(),
            trace: None,
            tool_calls: vec![call.clone()],
            reasoning: String::new(),
        }))
        .unwrap();
        let (reply, _answer) = channel();
        tx.send(Out::Approval { call, reply }).unwrap();
        app.drain();
        let text = screen(&mut app);
        assert!(text.contains("⏺ I'll fix it."), "{text}");
        assert!(text.contains("Edit(src/a.rs)"));
        assert!(text.contains("- let x = 1;"), "{text}");
        assert!(text.contains("+ let x = 2;"));
        assert!(text.contains("allow Edit?"));
        assert!(text.contains("y yes"));
    }

    fn enter(app: &mut App, text: &str) {
        app.editor.clear();
        app.completion = None;
        app.on_paste(text);
        app.completion = None;
        app.on_key(crossterm::event::KeyEvent::from(
            crossterm::event::KeyCode::Enter,
        ));
    }

    #[test]
    fn skills_run_as_slash_commands_and_show_in_the_menu() {
        let (mut app, _tx) = app();
        let dir = std::env::temp_dir().join(harness_core::new_id("arh-skill-ui"));
        std::fs::create_dir_all(dir.join("release")).unwrap();
        let file = dir.join("release/SKILL.md");
        std::fs::write(
            &file,
            "---\nname: release\ndescription: Cut a release\n---\nRun ./bump.sh then tag.",
        )
        .unwrap();
        app.skills = vec![harness_core::skills::Skill {
            name: "release".into(),
            description: "Cut a release".into(),
            path: file,
            project: false,
        }];
        app.editor.clear();
        app.on_paste("/rel");
        let text = screen(&mut app);
        assert!(text.contains("/release"), "{text}");
        assert!(text.contains("skill · Cut a release"), "{text}");
        enter(&mut app, "/release 1.2.0");
        assert!(app.running);
        assert!(screen(&mut app).contains("/release 1.2.0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn goal_continues_until_the_agent_says_done() {
        let (mut app, tx) = app();
        enter(&mut app, "/goal make the tests pass");
        assert!(app.running);
        assert_eq!(app.goal.as_ref().unwrap().rounds, 1);
        let finish = |app: &mut App, text: &str| {
            tx.send(Out::Delta(text.into())).unwrap();
            tx.send(Out::Done(harness_core::EndReason::Completed))
                .unwrap();
            app.drain();
        };
        finish(&mut app, "fixed one of two\nGOAL: CONTINUE");
        // Another round started on its own.
        assert!(app.running);
        assert_eq!(app.goal.as_ref().unwrap().rounds, 2);
        finish(&mut app, "all green\nGOAL: DONE");
        assert!(!app.running);
        assert!(app.goal.is_none());
        // Blocked pauses for the user.
        enter(&mut app, "/goal deploy");
        finish(&mut app, "GOAL: BLOCKED need the API token");
        assert!(!app.running);
        assert!(app.goal.as_ref().unwrap().paused);
    }

    #[test]
    fn bang_commands_run_and_ride_along_with_the_next_message() {
        let (mut app, _tx) = app();
        enter(&mut app, "!echo from-the-user");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.shell_context.is_empty() && std::time::Instant::now() < deadline {
            app.drain();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(app.shell_context.len(), 1);
        assert!(app.shell_context[0].contains("from-the-user"));
        assert!(screen(&mut app).contains("$ echo from-the-user"));
        enter(&mut app, "what did that print?");
        assert!(app.shell_context.is_empty());
        assert!(app.running);
    }

    #[test]
    fn slash_menu_and_queueing() {
        let (mut app, tx) = app();
        app.on_paste("/mo");
        let text = screen(&mut app);
        assert!(text.contains("/model"), "{text}");
        assert!(text.contains("Pick a model"));
        app.editor.clear();
        app.completion = None;
        app.running = true;
        app.on_paste("next please");
        app.on_key(crossterm::event::KeyEvent::from(
            crossterm::event::KeyCode::Enter,
        ));
        // Sent to the running agent (steering), not held until it finishes.
        assert!(app.queue.is_empty());
        assert_eq!(app.steering().take(), vec!["next please".to_string()]);
        // One that arrives too late for the run becomes the next prompt.
        app.steering().push("late one");
        tx.send(Out::Late(app.steering().take())).unwrap();
        app.drain();
        assert_eq!(app.queue.len(), 1);
    }
}
