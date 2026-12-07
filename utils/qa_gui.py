"""Tkinter GUI for the Q&A phase of the user study."""

import queue
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from typing import Callable, List, Optional


def run_qa_window(
    task_name: str,
    questions: list,
    answer_fn: Callable[[str], str],
    audio_mode: bool = False,
    whisper_model=None,
    speak_fn: Optional[Callable[[str], None]] = None,
    root=None,
) -> list:
    """Open a Tkinter Q&A window for the user study.

    Blocks until all questions are answered.
    Returns list of {'question': str, 'answer': str} dicts.
    """
    gui_q = queue.Queue()
    ctrl_q = queue.Queue()
    results = []

    def worker():
        try:
            _worker_body()
        except Exception as exc:
            print(f"[qa_gui] worker error: {exc}")
            gui_q.put(('done',))

    def _worker_body():
        from utils.audio import record_until_event, transcribe

        for idx, q_ref in enumerate(questions):
            q_num = idx + 1
            n = len(questions)

            gui_q.put(('question', q_num, n, q_ref))
            gui_q.put(('status', ''))
            gui_q.put(('answer', ''))
            gui_q.put(('transcription', ''))

            if audio_mode:
                gui_q.put(('btn', 'Start Recording'))
                ctrl_q.get()  # wait for Start Recording press

                stop_evt = threading.Event()
                gui_q.put(('status', 'Recording... press Stop when done.'))
                gui_q.put(('btn_red', 'Stop Recording'))

                audio_arr = [None]

                def _record(ev=stop_evt):
                    audio_arr[0] = record_until_event(ev)

                rec_thread = threading.Thread(target=_record, daemon=True)
                rec_thread.start()

                ctrl_q.get()  # wait for Stop Recording press
                stop_evt.set()
                rec_thread.join()

                gui_q.put(('status', 'Transcribing...'))
                gui_q.put(('btn', ''))

                question = transcribe(audio_arr[0], whisper_model)
                if not question.strip() or len(question.strip().split()) < 4:
                    question = q_ref
                gui_q.put(('transcription', f'Heard: "{question}"'))
            else:
                question = q_ref

            gui_q.put(('status', 'Thinking...'))
            _t0 = time.time()
            answer = answer_fn(question)
            gen_time = time.time() - _t0
            gui_q.put(('answer', answer))
            gui_q.put(('status', ''))

            label = 'Next Question' if idx < n - 1 else 'Finish'
            gui_q.put(('btn', label))

            results.append({'question': question, 'answer': answer, 'gen_time': gen_time})

            if speak_fn:
                from utils.audio import speak_subprocess
                speak_subprocess(answer)

            ctrl_q.get()  # wait for Next / Finish press

        gui_q.put(('done',))

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    _run_gui(task_name, gui_q, ctrl_q, root=root)
    t.join()
    return results


def _run_gui(task_name: str, gui_q: queue.Queue, ctrl_q: queue.Queue, root=None):
    owns_root = root is None
    if root is None:
        root = tk.Tk()
    else:
        for w in root.winfo_children():
            w.destroy()
        root.deiconify()
    root.title("Robot Explanation Study")
    root.configure(bg='#1e1e1e')
    root.geometry('960x620')
    root.resizable(True, True)

    title_font = tkfont.Font(family='Helvetica', size=13, weight='bold')
    prog_font = tkfont.Font(family='Helvetica', size=11)
    q_font = tkfont.Font(family='Helvetica', size=15)
    ans_font = tkfont.Font(family='Helvetica', size=13)
    status_font = tkfont.Font(family='Helvetica', size=11, slant='italic')
    btn_font = tkfont.Font(family='Helvetica', size=13, weight='bold')

    # Header
    title_lbl = tk.Label(
        root, text=f"Task: {task_name}",
        bg='#1e1e1e', fg='#64b5f6',
        font=title_font, anchor='w', wraplength=920, justify='left'
    )
    title_lbl.pack(padx=20, pady=(18, 2), fill='x')

    prog_lbl = tk.Label(root, text='', bg='#1e1e1e', fg='#9e9e9e', font=prog_font, anchor='w')
    prog_lbl.pack(padx=20, fill='x')

    tk.Frame(root, bg='#444', height=1).pack(fill='x', padx=20, pady=8)

    # Question
    tk.Label(root, text='Question:', bg='#1e1e1e', fg='#aaaaaa',
             font=status_font, anchor='w').pack(padx=20, fill='x')
    q_lbl = tk.Label(
        root, text='', bg='#2a2a2a', fg='#ffffff',
        font=q_font, anchor='nw', justify='left',
        wraplength=900, padx=12, pady=10, relief='flat'
    )
    q_lbl.pack(padx=20, pady=4, fill='x')

    # Transcription (shown only in audio mode)
    trans_lbl = tk.Label(
        root, text='', bg='#1e1e1e', fg='#80cbc4',
        font=status_font, anchor='w', wraplength=920
    )
    trans_lbl.pack(padx=20, fill='x')

    # Answer
    tk.Label(root, text='Robot answer:', bg='#1e1e1e', fg='#aaaaaa',
             font=status_font, anchor='w').pack(padx=20, pady=(10, 0), fill='x')
    ans_lbl = tk.Label(
        root, text='', bg='#1a2a1a', fg='#a5d6a7',
        font=ans_font, anchor='nw', justify='left',
        wraplength=900, padx=12, pady=10, relief='flat'
    )
    ans_lbl.pack(padx=20, pady=4, fill='x')

    # Status
    status_lbl = tk.Label(root, text='', bg='#1e1e1e', fg='#ffcc02', font=status_font)
    status_lbl.pack(pady=4)

    # Action button
    btn_var = tk.StringVar(value='')
    btn_enabled = [False]
    btn_color = ['#1565c0']

    def on_btn():
        if btn_enabled[0]:
            ctrl_q.put(('action',))

    action_btn = tk.Button(
        root, textvariable=btn_var,
        command=on_btn,
        bg='#3a3a3a', fg='#ffffff',
        font=btn_font, padx=24, pady=10,
        relief='flat', cursor='hand2',
        state='disabled'
    )
    action_btn.pack(pady=12)

    def poll():
        try:
            while True:
                msg = gui_q.get_nowait()
                kind = msg[0]
                if kind == 'question':
                    _, num, total, text = msg
                    prog_lbl.config(text=f'Question {num} of {total}')
                    q_lbl.config(text=text)
                    trans_lbl.config(text='')
                    ans_lbl.config(text='')
                elif kind == 'status':
                    status_lbl.config(text=msg[1])
                elif kind == 'answer':
                    ans_lbl.config(text=msg[1])
                elif kind == 'transcription':
                    trans_lbl.config(text=msg[1])
                elif kind == 'btn':
                    label = msg[1]
                    if label:
                        btn_var.set(label)
                        btn_enabled[0] = True
                        action_btn.config(state='normal', bg='#1565c0')
                    else:
                        btn_enabled[0] = False
                        action_btn.config(state='disabled', bg='#3a3a3a')
                elif kind == 'btn_red':
                    btn_var.set(msg[1])
                    btn_enabled[0] = True
                    action_btn.config(state='normal', bg='#b71c1c')
                elif kind == 'done':
                    if owns_root:
                        root.destroy()
                    else:
                        root.quit()
                    return
        except queue.Empty:
            pass
        root.after(50, poll)

    root.after(50, poll)
    root.mainloop()
