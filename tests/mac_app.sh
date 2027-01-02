#!/bin/bash
# Opens Butterfly.app on two small made-up clips and checks that it makes a reel, then that quitting stops its engine.
# For a Mac with a screen (GitHub's have one). Pictures of the window go to ./mac-app
set -eu
out="$PWD/mac-app"; clips="$(mktemp -d)/Made-up trip"; mkdir -p "$out" "$clips"
trap 'cp ~/Library/Logs/Butterfly.log "$out/" 2>/dev/null || true' EXIT
ffmpeg -v error -f lavfi -i testsrc2=size=1280x720:rate=30:duration=12 -f lavfi -i sine=frequency=440:duration=12 -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac -shortest "$clips/GX010001.MP4"
ffmpeg -v error -f lavfi -i mandelbrot=size=1280x720:rate=30 -t 12 -c:v libx264 -preset ultrafast -pix_fmt yuv420p "$clips/GX010002.MP4"
app="$HOME/Applications/Butterfly.app"
open "$app"
for i in $(seq 30); do grep -q "running at" ~/Library/Logs/Butterfly.log 2>/dev/null && break; sleep 1; done
sleep 4; screencapture -x "$out/1-first.png"
open -a "$app" "$clips"
for i in $(seq 120); do [ -s "$clips/.butterfly/wings.jpg" ] && break; sleep 1; done
[ -s "$clips/.butterfly/draft.mp4" ] || { screencapture -x "$out/failed.png"; echo "No reel was made"; exit 1; }
sleep 4; screencapture -x "$out/2-editor.png"
keys() { osascript -e "tell application \"System Events\" to $1" || true; }
keys 'set position of window 1 of process "Butterfly" to {0, 30}'
cat > "$clips/../click.swift" <<'SWIFT'
import CoreGraphics
import Foundation
let at = CGPoint(x: Double(CommandLine.arguments[1])!, y: Double(CommandLine.arguments[2])!)
for kind in [CGEventType.mouseMoved, .leftMouseDown, .leftMouseUp] {
    CGEvent(mouseEventSource: nil, mouseType: kind, mouseCursorPosition: at, mouseButton: .left)?.post(tap: .cghidEventTap)
    usleep(120_000)
}
SWIFT
swiftc -o "$clips/../click" "$clips/../click.swift"
"$clips/../click" 182 52                                   # Footage, in the page's own top bar, where the title bar also is
keys 'keystroke "k" using command down'
sleep 2; screencapture -x "$out/2b-footage-playing.png"
keys 'keystroke "0" using command down'
sleep 2; screencapture -x "$out/3-reels.png"
osascript -e 'quit app "Butterfly"'
for i in $(seq 10); do pgrep -f "butterfly.app --no-open" >/dev/null || { echo "The app made a reel, and its engine stopped with it"; exit 0; }; sleep 1; done
echo "The engine is still running after the app quit"; exit 1
