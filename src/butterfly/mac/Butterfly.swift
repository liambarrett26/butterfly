// Butterfly.app: a real Mac window, menus and file dialogs around the editor.
//
// The app starts this installation's own Python engine, reads the address it prints, and shows it in
// its window. The engine reads its input until it closes, so it stops when the app does, however that happens.
// Built by `butterfly-app --install` with the Command Line Tools; Xcode isn't needed.

import AppKit
import WebKit

let info = Bundle.main.infoDictionary ?? [:]
let logFile = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/Butterfly.log")

/// The page, which also takes a folder dropped anywhere on it.
final class Page: WKWebView {
    var dropped: ((URL) -> Void)?
    var hovering: ((Bool) -> Void)?

    private func folder(_ drag: NSDraggingInfo) -> URL? {
        let found = drag.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL]
        guard let first = found?.first else { return nil }
        return first.hasDirectoryPath ? first : first.deletingLastPathComponent()        // a clip means the folder it is in
    }
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard folder(sender) != nil else { return [] }
        hovering?(true)
        return .copy
    }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { folder(sender) == nil ? [] : .copy }
    override func draggingExited(_ sender: NSDraggingInfo?) { hovering?(false) }
    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool { folder(sender) != nil }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        hovering?(false)
        guard let url = folder(sender) else { return false }
        dropped?(url)
        return true
    }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

final class App: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuDelegate, NSMenuItemValidation, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandlerWithReply {
    var window: NSWindow!
    var page: Page!
    var engine: Process?
    var input: Pipe?
    var address: URL?
    var ready = false
    var waiting: URL?                                    // a folder opened before the window was ready
    var screen = "", folder = "", canUndo = false, canRedo = false, hasCut = false, exporting = false, quitting = false
    var press: NSEvent?
    var barPress = false
    let recent = NSMenu(title: "Open Recent")
    let barHeight: CGFloat = 44

    // MARK: starting and stopping

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenus()
        let setup = WKWebViewConfiguration()
        setup.mediaTypesRequiringUserActionForPlayback = []
        setup.preferences.isElementFullscreenEnabled = true
        setup.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "butterfly")
        page = Page(frame: .zero, configuration: setup)
        page.navigationDelegate = self
        page.uiDelegate = self
        page.allowsMagnification = false
        page.registerForDraggedTypes([.fileURL])
        page.dropped = { [weak self] in self?.open($0) }
        page.hovering = { [weak self] in self?.send("hover", $0) }

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1360, height: 860), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        window.title = "Butterfly"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.minSize = NSSize(width: 940, height: 620)
        window.tabbingMode = .disallowed
        window.isReleasedWhenClosed = false
        window.backgroundColor = NSColor(name: nil) { $0.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? NSColor(srgbRed: 0x14 / 255, green: 0x19 / 255, blue: 0x18 / 255, alpha: 1) : NSColor(srgbRed: 0xe4 / 255, green: 0xe8 / 255, blue: 0xe3 / 255, alpha: 1) }
        page.underPageBackgroundColor = window.backgroundColor
        page.setValue(false, forKey: "drawsBackground")
        window.contentView = page
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("Butterfly")
        placeLights()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .leftMouseDragged, .leftMouseUp]) { [weak self] event in
            guard let self else { return event }
            return self.mouse(event)
        }
        startEngine()
    }

    func startEngine() {
        guard let python = info["ButterflyPython"] as? String, FileManager.default.isExecutableFile(atPath: python) else {
            return stopped("The Python that Butterfly was installed with is gone.", "Run butterfly-app --install again.", again: false)
        }
        let p = Process(), out = Pipe(), keep = Pipe()
        p.executableURL = URL(fileURLWithPath: python)
        p.arguments = ["-u", "-m", "butterfly.app", "--no-open", "--with-window"]
        var env = ["PATH": info["ButterflyPath"] as? String ?? "/opt/homebrew/bin:/usr/bin:/bin"]
        if let source = info["ButterflySource"] as? String { env["PYTHONPATH"] = source }      // the copy that built this app, whichever else Python knows
        p.environment = ProcessInfo.processInfo.environment.merging(env) { $1 }
        p.standardInput = keep
        p.standardOutput = out
        p.standardError = out
        FileManager.default.createFile(atPath: logFile.path, contents: nil)
        let log = try? FileHandle(forWritingTo: logFile)
        var text = ""
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            log?.write(data)
            guard text.count < 20_000 else { return }
            text += String(decoding: data, as: UTF8.self)
            guard let r = text.range(of: #"http://127\.0\.0\.1:\d+/\?k=[\w-]+(?=\s)"#, options: .regularExpression), let url = URL(string: String(text[r])) else { return }
            text = String(repeating: " ", count: 20_000)
            DispatchQueue.main.async { self?.address = url; self?.page.load(URLRequest(url: url)) }
        }
        p.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self, !self.quitting else { return }
                self.ready = false
                self.stopped("Butterfly's engine has stopped.", "Everything up to your last change is saved. The details are in \(logFile.path).", again: true)
            }
        }
        do { try p.run() } catch { return stopped("Butterfly couldn't start its engine.", error.localizedDescription, again: true) }
        engine = p
        input = keep
    }

    func stopped(_ what: String, _ more: String, again: Bool) {
        let a = NSAlert()
        a.messageText = what
        a.informativeText = more
        if again { a.addButton(withTitle: "Start Again") }
        a.addButton(withTitle: "Quit")
        if a.runModal() == .alertFirstButtonReturn && again { startEngine() } else { quitting = true; NSApp.terminate(nil) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func windowShouldClose(_ sender: NSWindow) -> Bool { mayStop() }

    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        guard quitting || mayStop() else { return .terminateCancel }
        quitting = true
        return .terminateNow
    }

    func mayStop() -> Bool {
        guard exporting else { return true }
        let a = NSAlert()
        a.messageText = "Your video is still being exported."
        a.informativeText = "If you quit now, the export stops. Your reel is saved."
        a.addButton(withTitle: "Keep Exporting")
        a.addButton(withTitle: "Quit")
        let quit = a.runModal() == .alertSecondButtonReturn
        if quit { exporting = false }
        return quit
    }

    func applicationWillTerminate(_ note: Notification) {
        try? input?.fileHandleForWriting.close()
        guard let engine, engine.isRunning else { return }
        let until = Date().addingTimeInterval(2)
        while engine.isRunning && Date() < until { usleep(50_000) }
        if engine.isRunning { engine.terminate() }
    }

    // MARK: the window

    /// The close, minimise and zoom buttons sit in the middle of the page's own top bar.
    func placeLights() {
        guard !window.styleMask.contains(.fullScreen) else { return }
        for (i, kind) in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton].enumerated() {
            guard let b = window.standardWindowButton(kind), let bar = b.superview, let holder = bar.superview else { continue }
            if i == 0 {
                var f = holder.frame
                f.size.height = barHeight
                f.origin.y = window.frame.height - barHeight
                holder.frame = f
            }
            b.setFrameOrigin(NSPoint(x: 18 + CGFloat(i) * 20, y: (barHeight - b.frame.height) / 2))
        }
    }
    func windowDidResize(_ n: Notification) { if !window.styleMask.contains(.fullScreen) { placeLights() } }
    func windowDidUpdate(_ n: Notification) {            // macOS puts them back whenever the title or the focus changes
        guard !window.styleMask.contains(.fullScreen), let b = window.standardWindowButton(.closeButton), let holder = b.superview?.superview else { return }
        if holder.frame.height != barHeight || b.frame.origin.x != 18 || b.frame.origin.y != (barHeight - b.frame.height) / 2 { placeLights() }
    }
    func windowDidEnterFullScreen(_ n: Notification) { send("wide", true) }
    func windowWillExitFullScreen(_ n: Notification) { send("wide", false) }
    func windowDidExitFullScreen(_ n: Notification) { placeLights() }

    /// The title bar lies over the page's top bar and would take its clicks, so they are handed to the page.
    func mouse(_ e: NSEvent) -> NSEvent? {
        guard e.window === window else { return e }
        if e.type == .leftMouseDown {
            press = e
            let inBar = e.locationInWindow.y > window.frame.height - barHeight && e.locationInWindow.y < window.frame.height - 4
            barPress = inBar && e.locationInWindow.x > 84 && e.locationInWindow.x < window.frame.width - 6 && !window.styleMask.contains(.fullScreen) && window.attachedSheet == nil
        }
        guard barPress else { return e }
        switch e.type {
        case .leftMouseDown: window.makeFirstResponder(page); page.mouseDown(with: e)
        case .leftMouseDragged: page.mouseDragged(with: e)
        default: barPress = false; page.mouseUp(with: e)
        }
        return nil
    }

    // MARK: folders

    func open(_ url: URL) {
        guard ready else { waiting = url; return }
        window.makeKeyAndOrderFront(nil)
        send("open", url.path)
    }

    func application(_ app: NSApplication, open urls: [URL]) {
        guard let url = urls.first else { return }
        open(url.hasDirectoryPath ? url : url.deletingLastPathComponent())
    }

    func choose(_ what: String, _ done: @escaping (String?) -> Void) {
        let p = NSOpenPanel()
        p.canChooseDirectories = what == "folder"
        p.canChooseFiles = what != "folder"
        if what == "folder" {
            p.message = "Choose a folder of videos and photos"
            p.prompt = "Make a Reel"
        } else {
            p.message = "Choose a song"
            p.allowedContentTypes = [.audio]
        }
        p.beginSheetModal(for: window) { done($0 == .OK ? p.url?.path : nil) }
    }

    // MARK: talking to the page

    func send(_ name: String, _ value: Any? = nil) {
        guard ready else { return }
        var arg = ""
        if let value, let d = try? JSONSerialization.data(withJSONObject: value, options: .fragmentsAllowed) { arg = String(decoding: d, as: UTF8.self) }
        page.evaluateJavaScript("window.butterfly.\(name)(\(arg)); null")
    }

    func userContentController(_ c: WKUserContentController, didReceive message: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, let d = message.body as? [String: Any], let kind = d["kind"] as? String else { return replyHandler(nil, "not understood") }
        func at() -> NSPoint { NSPoint(x: d["x"] as? Double ?? 0, y: d["y"] as? Double ?? 0) }          // the page's view counts from the top, as the page does
        switch kind {
        case "choose":
            return choose(d["what"] as? String ?? "folder") { replyHandler($0, nil) }
        case "screen":
            screen = d["name"] as? String ?? ""
            if screen != "editor" { window.title = "Butterfly"; folder = ""; placeLights() }
        case "edit":
            canUndo = d["undo"] as? Bool ?? false
            canRedo = d["redo"] as? Bool ?? false
            hasCut = d["cut"] as? Bool ?? false
            let title = d["title"] as? String ?? "Butterfly"
            if window.title != title { window.title = title; placeLights() }
            folder = d["folder"] as? String ?? ""
        case "drag":
            if let press { window.performDrag(with: press) }
        case "zoom":
            if UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") == "Minimize" { window.miniaturize(nil) } else { window.zoom(nil) }
        case "progress":
            let share = d["share"] as? Double ?? -1
            exporting = share >= 0
            NSApp.dockTile.badgeLabel = exporting ? "\(Int(share * 100))%" : nil
        case "exported":
            exporting = false
            NSApp.dockTile.badgeLabel = nil
            if !NSApp.isActive { NSApp.requestUserAttention(.informationalRequest) }
        case "share":
            let files = (d["files"] as? [String] ?? []).map { URL(fileURLWithPath: $0) }
            let box = NSRect(origin: at(), size: NSSize(width: d["w"] as? Double ?? 1, height: d["h"] as? Double ?? 1))
            if !files.isEmpty { NSSharingServicePicker(items: files).show(relativeTo: box, of: page, preferredEdge: .minY) }
        case "menu":
            let m = NSMenu()
            add(m, "Swap…", "swap"); add(m, d["locked"] as? Bool == true ? "Unlock" : "Lock", "lock"); add(m, "Duplicate", "duplicate")
            m.addItem(.separator())
            add(m, "Remove", "remove")
            DispatchQueue.main.async { m.popUp(positioning: nil, at: at(), in: self.page) }
        default: break
        }
        replyHandler(nil, nil)
    }

    func webView(_ v: WKWebView, didFinish n: WKNavigation!) {
        ready = true
        if window.styleMask.contains(.fullScreen) { send("wide", true) }
        placeLights()
        if let waiting { self.waiting = nil; open(waiting) }
    }

    /// Only the engine's own page is ever shown here.
    func webView(_ v: WKWebView, decidePolicyFor a: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        decisionHandler(a.request.url?.host == "127.0.0.1" && a.request.url?.port == address?.port ? .allow : .cancel)
    }
    func webViewWebContentProcessDidTerminate(_ v: WKWebView) {
        ready = false
        if let address { page.load(URLRequest(url: address)) }
    }

    // MARK: menus

    @discardableResult
    func add(_ m: NSMenu, _ title: String, _ name: String, _ key: String = "", _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
        let i = NSMenuItem(title: title, action: #selector(run(_:)), keyEquivalent: key)
        i.keyEquivalentModifierMask = mods
        i.target = self
        i.representedObject = name
        m.addItem(i)
        return i
    }

    @objc func run(_ i: NSMenuItem) { if let name = i.representedObject as? String { send(name) } }
    @objc func openRecent(_ i: NSMenuItem) { if let path = i.representedObject as? String { open(URL(fileURLWithPath: path)) } }
    @objc func showFolder(_ i: NSMenuItem) { NSWorkspace.shared.open(URL(fileURLWithPath: folder)) }

    func validateMenuItem(_ i: NSMenuItem) -> Bool {
        if i.action == #selector(showFolder(_:)) { return !folder.isEmpty }
        guard i.action == #selector(run(_:)), let name = i.representedObject as? String else { return true }
        switch name {
        case "new": return ready
        case "undo", "redo": return ready && (screen == "editor" ? (name == "undo" ? canUndo : canRedo) || page.window?.firstResponder === page : false)
        case "duplicate", "remove", "lock", "swap": return screen == "editor" && hasCut
        case "export": return screen == "editor" && !exporting
        default: return screen == "editor"
        }
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        let file = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".config/butterfly/recent.json")
        let paths = (try? JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String]) ?? []
        for path in paths {
            let i = NSMenuItem(title: (path as NSString).lastPathComponent, action: #selector(openRecent(_:)), keyEquivalent: "")
            i.target = self
            i.representedObject = path
            i.toolTip = path
            menu.addItem(i)
        }
        if paths.isEmpty { menu.addItem(withTitle: "No reels yet", action: nil, keyEquivalent: "") }
    }

    func buildMenus() {
        let bar = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let m = NSMenu(title: title), holder = NSMenuItem()
            holder.submenu = m
            bar.addItem(holder)
            return m
        }
        let app = menu("Butterfly")
        app.addItem(withTitle: "About Butterfly", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Butterfly", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let others = app.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        others.keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Quit Butterfly", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let file = menu("File")
        add(file, "New Reel…", "new", "n")
        let holder = file.addItem(withTitle: "Open Recent", action: nil, keyEquivalent: "")
        holder.submenu = recent
        recent.delegate = self
        file.addItem(.separator())
        add(file, "All Reels", "reels", "0")
        let show = file.addItem(withTitle: "Show Folder in Finder", action: #selector(showFolder(_:)), keyEquivalent: "r")
        show.target = self
        file.addItem(.separator())
        add(file, "Export…", "export", "e")
        file.addItem(.separator())
        file.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")

        let edit = menu("Edit")
        add(edit, "Undo", "undo", "z")
        add(edit, "Redo", "redo", "z", [.command, .shift])
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        let reel = menu("Reel")
        add(reel, "Play or Pause", "play", "k")
        add(reel, "Another Take", "take", "t")
        add(reel, "Earlier Versions…", "versions")
        reel.addItem(.separator())
        add(reel, "Split at Playhead", "split", "b")
        add(reel, "Swap This Cut…", "swap")
        add(reel, "Duplicate This Cut", "duplicate", "d")
        add(reel, "Lock or Unlock This Cut", "lock", "l")
        add(reel, "Remove This Cut", "remove")
        reel.addItem(.separator())
        add(reel, "Save This Picture as a Photo", "still", "p", [.command, .shift])

        let view = menu("View")
        add(view, "Moments", "moments", "1")
        add(view, "Photos", "photos", "2")
        view.addItem(.separator())
        let full = view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        full.keyEquivalentModifierMask = [.command, .control]

        let win = menu("Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        NSApp.windowsMenu = win

        let help = menu("Help")
        add(help, "Keyboard Shortcuts", "shortcuts", "?", [.command])
        NSApp.helpMenu = help
        NSApp.mainMenu = bar
    }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
