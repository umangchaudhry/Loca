// Loca.app — a native window around Loca's web UI.
//
// The app owns the server's lifetime. It starts the bundled Python running
// `webui --linger --exit-with-parent`, shows the page once the server has
// written its URL, and stops the server with SIGTERM (so models unload cleanly)
// when the app quits. If the server exits on its own — ⚙ settings → quit Loca —
// the app follows it out. --exit-with-parent covers the one case this file
// cannot: the app itself crashing.
//
// Built by packaging/build.sh with plain `swiftc`; there is no Xcode project.

import Cocoa
import WebKit

let resources = Bundle.main.resourceURL!
let home = FileManager.default.homeDirectoryForCurrentUser
let logURL = home.appendingPathComponent(".loca/logs/webui.log")
let cliLink = "/usr/local/bin/loca"
let repoURL = URL(string: "https://github.com/umangchaudhry/Loca")!

final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var serverURL: URL?
    var urlFile: URL!
    var quitting = false
    var poll: Timer?

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        buildWindow()
        showStatus("Starting Loca…", detail: nil)
        // Resolving the login shell's environment can take a second or two, so
        // it happens off the main thread with the window already up.
        DispatchQueue.global(qos: .userInitiated).async {
            let env = serverEnvironment()
            DispatchQueue.main.async { self.startServer(env) }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        guard let proc = server, proc.isRunning else { return .terminateNow }
        quitting = true
        proc.terminate()  // SIGTERM: the server unloads its models, then exits
        // A server stuck mid-unload must not hold the app open forever.
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) {
            if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
        }
        return .terminateLater  // answered from serverExited
    }

    // MARK: server

    func startServer(_ env: [String: String]) {
        urlFile = FileManager.default.temporaryDirectory
            .appendingPathComponent("loca-app-\(getpid()).url")
        try? FileManager.default.removeItem(at: urlFile)

        let proc = Process()
        proc.executableURL = resources.appendingPathComponent("bin/loca-ui")
        proc.arguments = ["--no-browser", "--linger", "--exit-with-parent", "--url-file", urlFile.path]
        proc.currentDirectoryURL = home
        proc.environment = env
        if let log = openLog() {
            proc.standardOutput = log
            proc.standardError = log
        }
        proc.terminationHandler = { p in
            DispatchQueue.main.async { self.serverExited(p) }
        }
        do {
            try proc.run()
        } catch {
            showStatus("Loca could not start.", detail: error.localizedDescription)
            return
        }
        server = proc

        let deadline = Date().addingTimeInterval(120)
        poll = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] timer in
            guard let self else { return timer.invalidate() }
            if let url = self.readURL() {
                timer.invalidate()
                self.serverURL = url
                self.web.load(URLRequest(url: url))
            } else if Date() > deadline {
                timer.invalidate()
                self.showStatus("Loca is taking too long to start.", detail: nil)
            }
        }
    }

    func readURL() -> URL? {
        guard let text = try? String(contentsOf: urlFile, encoding: .utf8) else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // The server writes the whole URL, ending in "/"; anything else is a
        // read that raced the write.
        guard trimmed.hasPrefix("http://"), trimmed.hasSuffix("/") else { return nil }
        return URL(string: trimmed)
    }

    func serverExited(_ proc: Process) {
        poll?.invalidate()
        try? FileManager.default.removeItem(at: urlFile)
        server = nil
        if quitting {
            NSApp.reply(toApplicationShouldTerminate: true)
        } else if proc.terminationStatus == 0 && serverURL != nil {
            NSApp.terminate(nil)  // quit from inside the page
        } else {
            showStatus(
                "Loca stopped unexpectedly.",
                detail: "The server exited with status \(proc.terminationStatus).")
        }
    }

    func openLog() -> FileHandle? {
        let fm = FileManager.default
        try? fm.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Keep one previous log rather than growing forever.
        if let size = (try? fm.attributesOfItem(atPath: logURL.path))?[.size] as? Int, size > 5_000_000 {
            let old = logURL.appendingPathExtension("1")
            try? fm.removeItem(at: old)
            try? fm.moveItem(at: logURL, to: old)
        }
        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil)
        }
        let handle = try? FileHandle(forWritingTo: logURL)
        handle?.seekToEndOfFile()
        return handle
    }

    // MARK: window

    func buildWindow() {
        // The default (persistent) data store: the page keeps prompt history and
        // view toggles in localStorage.
        web = WKWebView(frame: .zero, configuration: WKWebViewConfiguration())
        web.navigationDelegate = self
        web.uiDelegate = self
        web.setValue(false, forKey: "drawsBackground")  // no white flash in dark mode

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 820),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false)
        window.title = "Loca"
        window.minSize = NSSize(width: 760, height: 480)
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("LocaMain")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func showStatus(_ title: String, detail: String?) {
        let esc = { (s: String) in
            s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
        }
        let failed = !title.hasSuffix("…")
        let extra = failed
            ? "<p>\(esc(detail ?? ""))</p><p><a href=\"loca-app://log\">Show the log</a></p>"
            : ""
        web.loadHTMLString("""
            <!doctype html><meta charset="utf-8">
            <style>
              :root { color-scheme: light dark; }
              body { font: 14px -apple-system, sans-serif; display: grid; place-items: center;
                     height: 100vh; margin: 0; color: CanvasText; background: Canvas; }
              div { text-align: center; max-width: 32em; }
              h1 { font-size: 17px; font-weight: 600; }
              p { opacity: .7; } a { color: LinkText; }
            </style>
            <div><h1>\(esc(title))</h1>\(extra)</div>
            """, baseURL: nil)
    }

    // MARK: navigation — the server's pages stay in the window, everything else
    // opens in the default browser.

    func isServer(_ url: URL) -> Bool {
        guard let base = serverURL else { return false }
        return url.host == base.host && url.port == base.port
    }

    func webView(
        _ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = action.request.url else { return decisionHandler(.allow) }
        if url.scheme == "loca-app" {
            if url.host == "log" { showLog(nil) }
            return decisionHandler(.cancel)
        }
        if isServer(url) || url.scheme == "about" {
            return decisionHandler(.allow)
        }
        NSWorkspace.shared.open(url)
        decisionHandler(.cancel)
    }

    // target="_blank" links
    func webView(
        _ webView: WKWebView, createWebViewWith config: WKWebViewConfiguration,
        for action: WKNavigationAction, windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = action.request.url { NSWorkspace.shared.open(url) }
        return nil
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        if let url = serverURL { webView.load(URLRequest(url: url)) }
    }

    // MARK: menu

    func buildMenu() {
        let main = NSMenu()

        let app = NSMenu()
        app.addItem(withTitle: "About Loca", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Install Command Line Tool…", action: #selector(installCLI(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Loca", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let others = app.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        others.keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Quit Loca", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        // Without an Edit menu, ⌘C/⌘V/⌘A never reach the web view.
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        // ⌘S is deliberately unbound: the page uses it to steer a running turn.
        let view = NSMenu(title: "View")
        view.addItem(withTitle: "Reload", action: #selector(reload(_:)), keyEquivalent: "r")
        view.addItem(.separator())
        view.addItem(withTitle: "Actual Size", action: #selector(zoomReset(_:)), keyEquivalent: "0")
        view.addItem(withTitle: "Zoom In", action: #selector(zoomIn(_:)), keyEquivalent: "=")
        view.addItem(withTitle: "Zoom Out", action: #selector(zoomOut(_:)), keyEquivalent: "-")

        let win = NSMenu(title: "Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        win.addItem(.separator())
        win.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")

        let help = NSMenu(title: "Help")
        help.addItem(withTitle: "Show Log", action: #selector(showLog(_:)), keyEquivalent: "")
        help.addItem(withTitle: "Loca on GitHub", action: #selector(openRepo(_:)), keyEquivalent: "")

        for (title, menu) in [("Loca", app), ("Edit", edit), ("View", view), ("Window", win), ("Help", help)] {
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            item.submenu = menu
            main.addItem(item)
        }
        NSApp.mainMenu = main
        NSApp.windowsMenu = win
        NSApp.helpMenu = help
    }

    @objc func reload(_ sender: Any?) {
        if let url = serverURL { web.load(URLRequest(url: url)) }
    }
    @objc func zoomReset(_ sender: Any?) { web.pageZoom = 1 }
    @objc func zoomIn(_ sender: Any?) { web.pageZoom = min(web.pageZoom + 0.1, 3) }
    @objc func zoomOut(_ sender: Any?) { web.pageZoom = max(web.pageZoom - 0.1, 0.5) }
    @objc func showLog(_ sender: Any?) {
        if FileManager.default.fileExists(atPath: logURL.path) { NSWorkspace.shared.open(logURL) }
    }
    @objc func openRepo(_ sender: Any?) { NSWorkspace.shared.open(repoURL) }

    /// (Re)link /usr/local/bin/loca to this copy of the app — for a moved app,
    /// or one installed by dragging rather than by Loca.pkg.
    @objc func installCLI(_ sender: Any?) {
        let target = resources.appendingPathComponent("bin/loca").path
        let alert = NSAlert()
        if (try? FileManager.default.destinationOfSymbolicLink(atPath: cliLink)) == target {
            alert.messageText = "The loca command is already installed."
            alert.informativeText = "\(cliLink) points to this copy of Loca."
            alert.runModal()
            return
        }
        let shq = { (s: String) in "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let command = "mkdir -p /usr/local/bin && ln -sfh \(shq(target)) \(shq(cliLink))"
        let asq = command.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        proc.arguments = ["-e", "do shell script \"\(asq)\" with administrator privileges"]
        proc.standardError = FileHandle.nullDevice
        do { try proc.run() } catch { return }
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else { return }  // cancelled at the password prompt
        alert.messageText = "Installed the loca command."
        alert.informativeText = "Open a new terminal window and run `loca`."
        alert.runModal()
    }
}

/// The environment the server (and so every command the agent runs) gets.
///
/// An app opened from the Finder or the Dock inherits launchd's bare
/// environment — PATH is /usr/bin:/bin:/usr/sbin:/sbin — so the agent could not
/// find git from Homebrew, node, or anything else the user's shell would. Ask
/// the user's login shell for its environment, the way VS Code does, and fall
/// back to our own if the shell is slow or odd.
func serverEnvironment() -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    let shell = String(cString: getpwuid(getuid()).pointee.pw_shell)
    let marker = "__LOCA_ENV_\(UUID().uuidString)__"
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: shell.isEmpty ? "/bin/zsh" : shell)
    proc.arguments = ["-l", "-i", "-c", "printf '%s' '\(marker)'; /usr/bin/env -0"]
    let out = Pipe()
    proc.standardOutput = out
    proc.standardError = FileHandle.nullDevice
    proc.standardInput = FileHandle.nullDevice
    guard (try? proc.run()) != nil else { return env }
    DispatchQueue.global().asyncAfter(deadline: .now() + 5) {
        if proc.isRunning { proc.terminate() }
    }
    let data = out.fileHandleForReading.readDataToEndOfFile()
    proc.waitUntilExit()
    guard let start = data.range(of: Data(marker.utf8)) else { return env }
    let skip: Set<String> = ["_", "SHLVL", "PWD", "OLDPWD"]
    for entry in data[start.upperBound...].split(separator: 0) {
        guard let line = String(data: Data(entry), encoding: .utf8),
              let eq = line.firstIndex(of: "=") else { continue }
        let key = String(line[..<eq])
        if !skip.contains(key) { env[key] = String(line[line.index(after: eq)...]) }
    }
    return env
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
