from time import perf_counter, sleep
import tkinter as tk
from tkinter import messagebox

import numpy as np
import taichi as ti


class Window:
    """Present Taichi pixels in a Tk window."""

    _KEYS = {"Escape": ti.ui.ESCAPE, "Tab": ti.ui.TAB, "ISO_Left_Tab": ti.ui.TAB}

    def __init__(self, title, resolution, resize=False, context_menu=()):
        self._root = tk.Tk()
        self._windowing_system = self._root.tk.call("tk", "windowingsystem")
        classic_tk = tk.TkVersion < 8.7
        middle, right = (3, 2) if classic_tk and self._windowing_system == "aqua" else (2, 3)
        self._mouse_buttons = {1: ti.ui.LMB, middle: ti.ui.MMB}
        self._wheel_scale = 120 if classic_tk and self._windowing_system == "aqua" else 1
        self._root.title(title)
        self._title = title
        width, height = resolution
        self._header = f"P6\n{width} {height}\n255\n".encode("ascii")
        self._image = tk.PhotoImage(width=width, height=height, master=self._root)
        self._view = tk.Label(self._root, image=self._image, borderwidth=0, highlightthickness=0)
        self._size = tuple(resolution)
        self._window_size = self._size
        self._resize_deadline = 0.0
        if resize:
            self._root.geometry(f"{width}x{height}")
            self._view.place(relx=0.5, rely=0.5, anchor="center")
            self._root.bind("<Configure>", self._configure)
        else:
            self._view.pack(expand=True)
        self._root.configure(background="black")
        self._root.protocol("WM_DELETE_WINDOW", self._stop)
        self._root.bind("<KeyPress>", self._key_press)
        self._root.bind("<KeyRelease>", self._key_release)
        self._root.bind("<FocusOut>", self._clear_input)
        self._view.bind("<Motion>", self._move_pointer)
        for button in self._mouse_buttons:
            self._view.bind(f"<ButtonPress-{button}>", self._mouse_press)
            self._view.bind(f"<ButtonRelease-{button}>", self._mouse_release)
        self._root.bind("<MouseWheel>", self._scroll)
        if classic_tk and self._windowing_system == "x11":
            self._root.bind("<Button-4>", lambda event: self._wheel.append((0, 120)))
            self._root.bind("<Button-5>", lambda event: self._wheel.append((0, -120)))
        if context_menu:
            self._menu = tk.Menu(self._root, tearoff=False)
            for label, action in context_menu:
                self._menu.add_command(label=label, command=lambda action=action: action(self))
            self._root.bind(f"<Button-{right}>", self._open_context_menu)
            if self._windowing_system == "aqua":
                self._view.bind("<Control-Button-1>", self._open_context_menu)

        self.running = True
        self._keys = set()
        self._cursor = (0.0, 0.0)
        self._wheel = []
        self._frame_start = self._fps_start = perf_counter()
        self._frames = 0

    def _stop(self):
        self.running = False

    def _clear_input(self, event):
        self._keys.clear()
        self._wheel.clear()

    def _key_press(self, event):
        self._keys.add(self._KEYS.get(event.keysym, event.keysym.lower()))

    def _key_release(self, event):
        self._keys.discard(self._KEYS.get(event.keysym, event.keysym.lower()))

    def _move_pointer(self, event):
        width, height = self._size
        self._cursor = (event.x / width, 1.0 - event.y / height)

    def _mouse_press(self, event):
        self._root.focus_set()
        self._move_pointer(event)
        self._keys.add(self._mouse_buttons[event.num])

    def _mouse_release(self, event):
        self._move_pointer(event)
        self._keys.discard(self._mouse_buttons[event.num])

    def _scroll(self, event):
        self._wheel.append((0, event.delta * self._wheel_scale))

    def _open_context_menu(self, event):
        self._clear_input(event)
        try:
            self._menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._menu.grab_release()

    def copy_text(self, text):
        self._root.clipboard_clear()
        self._root.clipboard_append(text)

    def read_text(self):
        try:
            return self._root.clipboard_get()
        except tk.TclError as exc:
            raise ValueError("Clipboard has no text") from exc

    def show_error(self, title, message):
        messagebox.showerror(title, message, parent=self._root)

    def poll_events(self):
        self._frame_start = perf_counter()
        self._root.update()

    def _configure(self, event):
        size = (event.width, event.height)
        if event.widget == self._root and min(size) > 1 and size != self._window_size:
            self._window_size = size
            self._resize_deadline = perf_counter() + 0.15

    def take_resize(self):
        if self._window_size != self._size and perf_counter() >= self._resize_deadline:
            return self._window_size
        return None

    def take_scroll_deltas(self):
        deltas, self._wheel = self._wheel, []
        return deltas

    def is_pressed(self, key):
        if key == ti.ui.SHIFT:
            return "shift_l" in self._keys or "shift_r" in self._keys
        return key in self._keys

    def get_cursor_pos(self):
        return self._cursor

    def set_image(self, pixels):
        size = tuple(pixels.shape)
        if size != self._size:
            self._size = size
            width, height = size
            self._header = f"P6\n{width} {height}\n255\n".encode("ascii")
            self._image.configure(width=width, height=height)
        rgb = pixels.to_numpy().transpose(1, 0, 2)[::-1]
        np.clip(rgb, 0.0, 1.0, out=rgb)
        rgb *= 255.0
        self._image.configure(format="PPM", data=self._header + rgb.astype(np.uint8).tobytes())

    def show(self):
        self._root.update_idletasks()
        now = perf_counter()
        self._frames += 1
        elapsed = now - self._fps_start
        if elapsed >= 1.0:
            self._root.title(f"{self._title} ({self._frames / elapsed:.1f} FPS)")
            self._fps_start = now
            self._frames = 0
        sleep(max(0.0, 1.0 / 60.0 - (now - self._frame_start)))

    def close(self):
        self._image = None
        self._root.destroy()
