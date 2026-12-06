import cv2
import customtkinter as ctk
import threading
import time

from tkinter import filedialog
from pathlib import Path
from PIL import Image

from database import (
    initialize_database,
    save_session,
    get_sessions,
    get_summary,
    get_exercise_summary,
    get_daily_progress,
)
from pose_detector import PoseDetector
from squat_analyzer import SquatAnalyzer
from pushup_analyzer import PushupAnalyzer
from jumping_jacks_analyzer import JumpingJacksAnalyzer


# ============================================================
# CONFIGURATION
# ============================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#0B1120"
PANEL = "#111C31"
CARD = "#17263D"
BORDER = "#263A57"
TEXT = "#F8FAFC"
MUTED = "#8498B5"
GREEN = "#34D399"


class FitVisionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        initialize_database()

        self.title("FitVision AI - Smart Fitness Coach")
        self.geometry("1250x800")
        self.minsize(1050, 700)
        self.configure(fg_color=BG)

        # Worker/thread state
        self.worker_thread = None
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.data_lock = threading.Lock()

        self.latest_frame = None
        self.latest_results = {
            "counter": 0,
            "incorrect_counter": 0,
            "total_attempts": 0,
            "stage": "UP",
            "angle": 0,
            "feedback": "Press START to begin",
            "feedback_type": "info",
        }

        self.app_status = "Ready"
        self.error_message = ""
        self.session_start = None
        self.session_elapsed = 0.0
        self.video_image = None
        self.exercise_var = ctk.StringVar(value="Squat")

        # Navigation state
        self.current_page = None

        self.create_interface()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self.update_interface)

    # ========================================================
    # MAIN INTERFACE AND NAVIGATION
    # ========================================================

    def create_interface(self):
        self.grid_columnconfigure((0, 1), weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header stays visible on every page.
        header = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=18)
        header.grid(row=0, column=0, columnspan=2, padx=18, pady=(16, 8), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, padx=(22, 10), pady=12, sticky="w")
        ctk.CTkLabel(
            brand, text="FITVISION", text_color=TEXT,
            font=("Segoe UI", 24, "bold")
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand, text="AI  /  SMART FITNESS COACH", text_color=MUTED,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w")

        self.exercise_menu = ctk.CTkOptionMenu(
            header,
            values=["Squat", "Push-up", "Jumping Jacks"],
            variable=self.exercise_var,
            width=155,
            height=38,
            fg_color="#243653",
            button_color="#3B82F6",
            button_hover_color="#2563EB",
            dropdown_fg_color=CARD,
            font=("Segoe UI", 12, "bold"),
        )
        self.exercise_menu.grid(row=0, column=1, padx=8, pady=14)

        self.status_label = ctk.CTkLabel(
            header, text="● READY", text_color=GREEN,
            font=("Segoe UI", 11, "bold")
        )
        self.status_label.grid(row=0, column=2, padx=10, pady=14)

        self.home_button = ctk.CTkButton(
            header, text="HOME", width=72, height=38,
            fg_color="#243653", hover_color="#344E75",
            command=self.show_home
        )
        self.home_button.grid(row=0, column=3, padx=4, pady=14)

        self.analytics_button = ctk.CTkButton(
            header, text="ANALYTICS", width=105, height=38,
            fg_color="#0E7490", hover_color="#155E75",
            command=self.show_analytics_dashboard
        )
        self.analytics_button.grid(row=0, column=4, padx=4, pady=14)

        self.history_button = ctk.CTkButton(
            header, text="WORKOUT HISTORY", width=140, height=38,
            fg_color="#6D5DFB", hover_color="#5747E8",
            command=self.show_history
        )
        self.history_button.grid(row=0, column=5, padx=(4, 18), pady=14)

        # One central area is shared by HOME, ANALYTICS and HISTORY.
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.grid(row=1, column=0, columnspan=2, padx=18, pady=8, sticky="nsew")
        self.content_frame.grid_columnconfigure((0, 1), weight=1)
        self.content_frame.grid_rowconfigure(0, weight=1)

        self.home_page = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.home_page.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.home_page.grid_columnconfigure(0, weight=3)
        self.home_page.grid_columnconfigure(1, weight=2)
        self.home_page.grid_rowconfigure(0, weight=1)

        self.create_home_page()

        footer = ctk.CTkLabel(
            self,
            text="FITVISION AI  •  HUMAN POSE ESTIMATION  •  MEDIAPIPE + OPENCV",
            font=("Segoe UI", 9, "bold"), text_color="#526783"
        )
        footer.grid(row=2, column=0, columnspan=2, pady=(3, 8))

    def create_home_page(self):
        # ---------------- CAMERA PANEL ----------------
        camera_panel = ctk.CTkFrame(
            self.home_page, fg_color=PANEL, corner_radius=18,
            border_width=1, border_color="#1E2D45"
        )
        camera_panel.grid(row=0, column=0, padx=(0, 9), pady=0, sticky="nsew")
        camera_panel.grid_columnconfigure(0, weight=1)
        camera_panel.grid_rowconfigure(1, weight=1)

        camera_heading = ctk.CTkFrame(camera_panel, fg_color="transparent")
        camera_heading.grid(row=0, column=0, padx=20, pady=(15, 6), sticky="ew")
        camera_heading.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            camera_heading, text="LIVE WORKOUT", text_color=TEXT,
            font=("Segoe UI", 16, "bold")
        ).grid(row=0, column=0, sticky="w")
        self.camera_mode_label = ctk.CTkLabel(
            camera_heading, text="POSE DETECTION READY", text_color="#7F93B2",
            font=("Segoe UI", 9, "bold")
        )
        self.camera_mode_label.grid(row=0, column=1, sticky="e")

        self.video_label = ctk.CTkLabel(
            camera_panel,
            text="\n\nCAMERA PREVIEW\n\nSelect an exercise, then press START\nor load a workout video.",
            font=("Segoe UI", 15), text_color="#91A4C0",
            fg_color="#080F1C", corner_radius=14
        )
        self.video_label.grid(row=1, column=0, padx=16, pady=9, sticky="nsew")

        controls = ctk.CTkFrame(camera_panel, fg_color="transparent")
        controls.grid(row=2, column=0, padx=8, pady=(7, 13))

        self.start_button = ctk.CTkButton(
            controls, text="▶  START CAMERA", width=150, height=40,
            fg_color="#16A36A", hover_color="#128354",
            command=self.start_camera
        )
        self.start_button.grid(row=0, column=0, padx=4, pady=4)

        self.stop_button = ctk.CTkButton(
            controls, text="■  STOP", width=90, height=40,
            fg_color="#B9384A", hover_color="#982D3C",
            command=self.stop_camera, state="disabled"
        )
        self.stop_button.grid(row=0, column=1, padx=4, pady=4)

        self.reset_button = ctk.CTkButton(
            controls, text="↻  RESET", width=90, height=40,
            fg_color="#263B5C", hover_color="#344E75",
            command=self.reset_counter
        )
        self.reset_button.grid(row=0, column=2, padx=4, pady=4)

        self.video_button = ctk.CTkButton(
            controls, text="▶  OPEN VIDEO", width=125, height=40,
            fg_color="#6D5DFB", hover_color="#5747E8",
            command=self.start_video
        )
        self.video_button.grid(row=0, column=3, padx=4, pady=4)

        # ---------------- LIVE SESSION PANEL ----------------
        right_panel = ctk.CTkFrame(
            self.home_page, fg_color=PANEL, corner_radius=18,
            border_width=1, border_color="#1E2D45"
        )
        right_panel.grid(row=0, column=1, padx=(9, 0), pady=0, sticky="nsew")
        right_panel.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            right_panel, text="SESSION OVERVIEW", text_color=TEXT,
            font=("Segoe UI", 16, "bold")
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(16, 3), sticky="w")
        ctk.CTkLabel(
            right_panel, text="Your performance, tracked in real time",
            text_color=MUTED, font=("Segoe UI", 10)
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 9), sticky="w")

        self.counter_title, self.counter_value = self.create_stat_card(
            right_panel, "CORRECT REPS", "0", 2, 0, "#16A36A"
        )
        self.incorrect_title, self.incorrect_value = self.create_stat_card(
            right_panel, "INCORRECT", "0", 2, 1, "#E05A67"
        )
        self.attempts_title, self.attempts_value = self.create_stat_card(
            right_panel, "TOTAL ATTEMPTS", "0", 3, 0, "#60A5FA"
        )
        self.duration_title, self.duration_value = self.create_stat_card(
            right_panel, "SESSION TIME", "00:00", 3, 1, "#A78BFA"
        )
        self.angle_title, self.angle_value = self.create_stat_card(
            right_panel, "BODY ANGLE", "0°", 4, 0, "#FBBF24"
        )
        self.stage_title, self.stage_value = self.create_stat_card(
            right_panel, "MOVEMENT STAGE", "READY", 4, 1, "#38BDF8"
        )

        feedback_frame = ctk.CTkFrame(
            right_panel, fg_color="#0B1628", corner_radius=13,
            border_width=1, border_color="#243653"
        )
        feedback_frame.grid(row=5, column=0, columnspan=2, padx=12, pady=(11, 9), sticky="ew")
        ctk.CTkLabel(
            feedback_frame, text="AI COACH", text_color="#93A8C7",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", padx=13, pady=(9, 3))
        self.feedback_value = ctk.CTkLabel(
            feedback_frame, text="Ready when you are. Start your workout!",
            font=("Segoe UI", 12, "bold"), text_color="#E2E8F0",
            wraplength=330, justify="left", anchor="w"
        )
        self.feedback_value.pack(fill="x", padx=13, pady=(2, 11))

        self.exercise_hint_label = ctk.CTkLabel(
            right_panel,
            text="Tip: Keep your full body visible inside the camera frame.",
            text_color=MUTED, font=("Segoe UI", 10),
            wraplength=330, justify="left"
        )
        self.exercise_hint_label.grid(
            row=6, column=0, columnspan=2, padx=16, pady=(0, 10), sticky="w"
        )

    def create_stat_card(self, parent, title, value, row, column=0, accent="#60A5FA"):
        card = ctk.CTkFrame(
            parent, fg_color=CARD, corner_radius=12,
            border_width=1, border_color=BORDER
        )
        card.grid(row=row, column=column, padx=6, pady=5, sticky="nsew")
        ctk.CTkFrame(card, fg_color=accent, height=3, corner_radius=2).pack(
            fill="x", padx=10, pady=(8, 5)
        )
        label = ctk.CTkLabel(
            card, text=title, font=("Segoe UI", 9, "bold"), text_color="#8FA3BF"
        )
        label.pack(pady=(2, 1))
        value_label = ctk.CTkLabel(
            card, text=value, font=("Segoe UI", 23, "bold"), text_color=TEXT
        )
        value_label.pack(pady=(0, 8))
        return label, value_label

    def clear_current_page(self):
        if self.current_page is not None:
            self.current_page.destroy()
            self.current_page = None

    def show_home(self):
        self.clear_current_page()
        self.home_page.grid()

    # ========================================================
    # ANALYTICS PAGE - INSIDE THE MAIN WINDOW
    # ========================================================

    def show_analytics_dashboard(self):
        self.home_page.grid_remove()
        self.clear_current_page()

        page = ctk.CTkScrollableFrame(self.content_frame, fg_color=BG, corner_radius=15)
        page.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.current_page = page

        summary = get_summary()
        exercises = get_exercise_summary()
        daily_progress = get_daily_progress(7)

        total_sessions = int(summary.get("total_sessions", 0))
        total_reps = int(summary.get("total_repetitions", 0))
        total_seconds = int(summary.get("total_duration", 0))
        total_minutes = total_seconds // 60
        avg_reps = round(total_reps / total_sessions, 1) if total_sessions else 0

        ctk.CTkLabel(
            page, text="PERFORMANCE ANALYTICS", font=("Segoe UI", 25, "bold"),
            text_color=TEXT
        ).pack(anchor="w", padx=22, pady=(20, 2))
        ctk.CTkLabel(
            page, text="Your training activity, consistency and exercise distribution",
            font=("Segoe UI", 12), text_color=MUTED
        ).pack(anchor="w", padx=22, pady=(0, 16))

        # KPI cards
        stats_frame = ctk.CTkFrame(page, fg_color="transparent")
        stats_frame.pack(fill="x", padx=12, pady=(0, 14))
        for col in range(4):
            stats_frame.grid_columnconfigure(col, weight=1, uniform="kpi")
        stats = [
            ("TOTAL SESSIONS", f"{total_sessions}", "Training sessions", "#60A5FA"),
            ("TOTAL REPETITIONS", f"{total_reps}", "All exercises", GREEN),
            ("TRAINING TIME", f"{total_minutes} min", f"{total_seconds % 60:02d} sec extra", "#A78BFA"),
            ("AVG. REPS / SESSION", f"{avg_reps}", "Average volume", "#FBBF24"),
        ]
        for col, (heading, value, detail, accent) in enumerate(stats):
            card = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=14,
                                border_width=1, border_color=BORDER)
            card.grid(row=0, column=col, padx=6, sticky="nsew")
            ctk.CTkFrame(card, fg_color=accent, height=4, corner_radius=4).pack(fill="x", padx=10, pady=(9, 0))
            ctk.CTkLabel(card, text=heading, font=("Segoe UI", 9, "bold"),
                         text_color=MUTED).pack(anchor="w", padx=13, pady=(12, 3))
            ctk.CTkLabel(card, text=value, font=("Segoe UI", 25, "bold"),
                         text_color=TEXT).pack(anchor="w", padx=13)
            ctk.CTkLabel(card, text=detail, font=("Segoe UI", 9),
                         text_color=MUTED).pack(anchor="w", padx=13, pady=(1, 12))

        # Chart containers
        charts_grid = ctk.CTkFrame(page, fg_color="transparent")
        charts_grid.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        charts_grid.grid_columnconfigure((0, 1), weight=1, uniform="charts")
        charts_grid.grid_rowconfigure((0, 1), weight=1)

        def chart_panel(title, subtitle, row, column):
            panel = ctk.CTkFrame(charts_grid, fg_color=PANEL, corner_radius=14,
                                 border_width=1, border_color=BORDER)
            panel.grid(row=row, column=column, padx=6, pady=6, sticky="nsew")
            ctk.CTkLabel(panel, text=title, font=("Segoe UI", 14, "bold"),
                         text_color=TEXT).pack(anchor="w", padx=15, pady=(13, 1))
            ctk.CTkLabel(panel, text=subtitle, font=("Segoe UI", 10),
                         text_color=MUTED).pack(anchor="w", padx=15, pady=(0, 5))
            return panel

        line_panel = chart_panel("WEEKLY ACTIVITY", "Repetitions completed per day", 0, 0)
        pie_panel = chart_panel("EXERCISE DISTRIBUTION", "Share of total repetitions", 0, 1)
        bar_panel = chart_panel("EXERCISE COMPARISON", "Repetitions completed by exercise", 1, 0)
        insight_panel = chart_panel("TRAINING OVERVIEW", "A quick breakdown of your activity", 1, 1)

        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

            def embed_chart(panel, fig):
                fig.patch.set_facecolor(PANEL)
                canvas = FigureCanvasTkAgg(fig, master=panel)
                canvas.draw()
                canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(0, 8))

            # Line chart: daily repetition progress
            dates = [str(day.get("date", ""))[-5:] for day in daily_progress]
            daily_reps = [int(day.get("repetitions", 0)) for day in daily_progress]
            fig1 = Figure(figsize=(5.0, 2.55), dpi=90, tight_layout=True)
            ax1 = fig1.add_subplot(111)
            ax1.set_facecolor(PANEL)
            ax1.plot(dates, daily_reps, color="#38BDF8", marker="o", linewidth=2.5,
                     markersize=6, markerfacecolor="#34D399")
            ax1.fill_between(range(len(daily_reps)), daily_reps, color="#38BDF8", alpha=0.13)
            ax1.set_ylim(bottom=0)
            ax1.grid(axis="y", color="#33445F", alpha=0.55, linestyle="--")
            ax1.tick_params(colors="#AFC0D8", labelsize=8)
            for spine in ax1.spines.values(): spine.set_color("#33445F")
            ax1.set_ylabel("Repetitions", color=MUTED, fontsize=8)
            embed_chart(line_panel, fig1)

            # Pie chart: distribution by exercise
            labels = [str(item.get("exercise", "Exercise")) for item in exercises]
            values = [int(item.get("repetitions", 0)) for item in exercises]
            fig2 = Figure(figsize=(5.0, 2.55), dpi=90, tight_layout=True)
            ax2 = fig2.add_subplot(111)
            ax2.set_facecolor(PANEL)
            if sum(values) > 0:
                wedges, _, _ = ax2.pie(
                    values, startangle=90, autopct="%1.0f%%", pctdistance=0.72,
                    textprops={"color": "#F8FAFC", "fontsize": 8},
                    colors=["#38BDF8", "#34D399", "#A78BFA", "#FBBF24"][:len(values)],
                    wedgeprops={"width": 0.42, "edgecolor": PANEL, "linewidth": 2}
                )
                ax2.legend(wedges, labels, loc="center left", bbox_to_anchor=(0.88, 0.5),
                           frameon=False, labelcolor="#DCE6F5", fontsize=8)
            else:
                ax2.text(0, 0, "No data yet", color=MUTED, ha="center", va="center")
            embed_chart(pie_panel, fig2)

            # Bar chart: exercise comparison
            fig3 = Figure(figsize=(5.0, 2.55), dpi=90, tight_layout=True)
            ax3 = fig3.add_subplot(111)
            ax3.set_facecolor(PANEL)
            if labels:
                bars = ax3.bar(labels, values, color=["#38BDF8", "#34D399", "#A78BFA"][:len(labels)],
                               width=0.58)
                ax3.bar_label(bars, padding=3, color="#E2E8F0", fontsize=8)
            ax3.set_ylim(bottom=0)
            ax3.grid(axis="y", color="#33445F", alpha=0.5, linestyle="--")
            ax3.set_axisbelow(True)
            ax3.tick_params(colors="#AFC0D8", labelsize=8, axis="x", rotation=8)
            ax3.tick_params(colors="#AFC0D8", labelsize=8, axis="y")
            for spine in ax3.spines.values(): spine.set_color("#33445F")
            ax3.set_ylabel("Repetitions", color=MUTED, fontsize=8)
            embed_chart(bar_panel, fig3)

        except ImportError:
            for panel in (line_panel, pie_panel, bar_panel):
                ctk.CTkLabel(panel, text="Charts require Matplotlib.\nRun: pip install matplotlib",
                             text_color="#FBBF24", font=("Segoe UI", 11)).pack(pady=35)

        # Insight / detailed exercise stats
        if not exercises:
            ctk.CTkLabel(insight_panel, text="No workout data available yet.",
                         text_color=MUTED).pack(padx=15, pady=22)
        else:
            for item in exercises:
                row = ctk.CTkFrame(insight_panel, fg_color=CARD, corner_radius=9)
                row.pack(fill="x", padx=12, pady=5)
                left = ctk.CTkFrame(row, fg_color="transparent")
                left.pack(side="left", padx=10, pady=8)
                ctk.CTkLabel(left, text=str(item.get("exercise", "Exercise")),
                             font=("Segoe UI", 11, "bold"), text_color=TEXT).pack(anchor="w")
                ctk.CTkLabel(left,
                             text=f'{item.get("sessions", 0)} sessions  •  {int(item.get("duration", 0) // 60)} min',
                             font=("Segoe UI", 9), text_color=MUTED).pack(anchor="w")
                ctk.CTkLabel(row, text=f'{item.get("repetitions", 0)} reps',
                             font=("Segoe UI", 13, "bold"), text_color=GREEN).pack(side="right", padx=12)

        ctk.CTkLabel(page, text="FITVISION AI  •  PERSONAL TRAINING INSIGHTS",
                     font=("Segoe UI", 9, "bold"), text_color="#607795").pack(pady=(2, 15))

    # ========================================================
    # WORKOUT HISTORY PAGE - INSIDE THE MAIN WINDOW
    # ========================================================

    def show_history(self):
        self.home_page.grid_remove()
        self.clear_current_page()

        page = ctk.CTkScrollableFrame(
            self.content_frame, fg_color=BG, corner_radius=15
        )
        page.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.current_page = page

        summary = get_summary()
        sessions = get_sessions(limit=50)

        ctk.CTkLabel(page, text="WORKOUT HISTORY", font=("Segoe UI", 26, "bold"),
                     text_color=TEXT).pack(anchor="w", padx=20, pady=(20, 3))
        ctk.CTkLabel(page, text="Review your recent training sessions",
                     font=("Segoe UI", 12), text_color=MUTED).pack(
                         anchor="w", padx=20, pady=(0, 18)
                     )

        stats_frame = ctk.CTkFrame(page, fg_color="transparent")
        stats_frame.pack(fill="x", padx=12, pady=5)
        stats_frame.grid_columnconfigure((0, 1, 2), weight=1)
        minutes = int(summary["total_duration"] // 60)
        seconds = int(summary["total_duration"] % 60)
        stats = [
            ("TOTAL SESSIONS", summary["total_sessions"]),
            ("TOTAL REPETITIONS", summary["total_repetitions"]),
            ("TOTAL TIME", f"{minutes:02d}:{seconds:02d}"),
        ]
        for index, (label, value) in enumerate(stats):
            card = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=12)
            card.grid(row=0, column=index, padx=7, sticky="nsew")
            ctk.CTkLabel(card, text=label, font=("Segoe UI", 10, "bold"),
                         text_color=MUTED).pack(pady=(15, 5))
            ctk.CTkLabel(card, text=str(value), font=("Segoe UI", 24, "bold"),
                         text_color=TEXT).pack(pady=(0, 15))

        ctk.CTkLabel(page, text="RECENT SESSIONS", font=("Segoe UI", 16, "bold"),
                     text_color=TEXT).pack(anchor="w", padx=20, pady=(24, 12))

        if not sessions:
            ctk.CTkLabel(page, text="No workout sessions recorded yet.",
                         font=("Segoe UI", 14), text_color=MUTED).pack(pady=30)
            return

        for session in sessions:
            (session_id, exercise, source_type, video_name,
             repetitions, duration, created_at) = session
            row = ctk.CTkFrame(page, fg_color=CARD, corner_radius=12,
                               border_width=1, border_color=BORDER)
            row.pack(fill="x", padx=18, pady=6)
            row.grid_columnconfigure(0, weight=1)

            source_label = str(source_type).upper()
            if video_name:
                source_label += f" | {video_name}"

            ctk.CTkLabel(row, text=f"SESSION #{session_id}  •  {exercise}",
                         font=("Segoe UI", 14, "bold"), text_color=TEXT).grid(
                             row=0, column=0, sticky="w", padx=16, pady=(12, 3)
                         )
            ctk.CTkLabel(row, text=f"{source_label}  •  {created_at}",
                         font=("Segoe UI", 10), text_color=MUTED).grid(
                             row=1, column=0, sticky="w", padx=16, pady=(0, 12)
                         )
            duration_text = f"{int(duration // 60):02d}:{int(duration % 60):02d}"
            ctk.CTkLabel(row, text=f"{repetitions} REPS  |  {duration_text}",
                         font=("Segoe UI", 13, "bold"), text_color=GREEN).grid(
                             row=0, column=1, rowspan=2, padx=20
                         )

    # ========================================================
    # CAMERA / VIDEO STARTUP
    # ========================================================

    def start_camera(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        self.start_session("webcam", None)

    def start_video(self):
        video_path = filedialog.askopenfilename(
            title="Select a workout video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if not video_path:
            return
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        self.start_session("video", video_path)

    def start_session(self, source_type, video_path):
        self.stop_event.clear()
        self.reset_event.clear()
        self.session_start = time.monotonic()
        self.session_elapsed = 0.0
        exercise = self.exercise_var.get()
        initial_stage = "CLOSED" if exercise == "Jumping Jacks" else "UP"
        with self.data_lock:
            self.latest_frame = None
            self.latest_results = {
                "counter": 0, "incorrect_counter": 0, "total_attempts": 0,
                "stage": initial_stage, "angle": 0,
                "feedback": "Initializing...", "feedback_type": "info",
            }
            self.app_status = "Starting"
            self.error_message = ""
        self.worker_thread = threading.Thread(
            target=self.camera_worker,
            args=(source_type, video_path, exercise),
            daemon=True,
        )
        self.worker_thread.start()

    # ========================================================
    # CAMERA PROCESSING THREAD
    # ========================================================

    def camera_worker(self, source_type, video_path=None, exercise="Squat"):
        cap = None
        detector = None
        analyzer = None
        session_initialized = False
        worker_start_time = None

        try:
            cap = cv2.VideoCapture(0) if source_type == "webcam" else cv2.VideoCapture(video_path)
            if not cap.isOpened():
                if source_type == "video":
                    raise RuntimeError("Cannot open the selected video file.")
                raise RuntimeError("Cannot access the webcam.")

            detector = PoseDetector()
            if exercise == "Push-up":
                analyzer = PushupAnalyzer()
            elif exercise == "Jumping Jacks":
                analyzer = JumpingJacksAnalyzer()
            else:
                analyzer = SquatAnalyzer()

            session_initialized = True
            worker_start_time = time.monotonic()
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if not video_fps or video_fps <= 0:
                video_fps = 30.0
            video_fps = min(video_fps, 60.0)
            frame_interval = 1.0 / video_fps
            video_frame_index = 0

            with self.data_lock:
                self.app_status = "Running"

            while not self.stop_event.is_set():
                frame_start = time.monotonic()
                ret, frame = cap.read()
                if not ret:
                    if source_type == "video":
                        break
                    raise RuntimeError("Cannot read webcam frame.")

                frame = cv2.flip(frame, 1)
                height, width, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if source_type == "video":
                    timestamp_ms = int(video_frame_index * 1000 / video_fps)
                    landmarks = detector.detect_pose(rgb_frame, timestamp_ms)
                    video_frame_index += 1
                else:
                    landmarks = detector.detect_pose(rgb_frame)

                if self.reset_event.is_set():
                    analyzer.reset()
                    worker_start_time = time.monotonic()
                    self.reset_event.clear()

                results = analyzer.analyze(landmarks, width, height)

                if landmarks is not None:
                    self.draw_pose(frame, landmarks)

                # Keep the camera/video image clean: pose skeleton is drawn above,
                # while counters, angles and coaching messages remain in the UI panel.
                with self.data_lock:
                    self.latest_frame = frame.copy()
                    self.latest_results = results.copy()

                if source_type == "video":
                    remaining = frame_interval - (time.monotonic() - frame_start)
                    if remaining > 0:
                        time.sleep(remaining)

        except Exception as error:
            with self.data_lock:
                self.error_message = str(error)
                self.app_status = "Error"

        finally:
            if cap is not None:
                cap.release()
            if detector is not None:
                try:
                    detector.close()
                except Exception as close_error:
                    print(f"MediaPipe close warning: {close_error}")

            duration = 0.0
            if worker_start_time is not None:
                duration = max(0.0, time.monotonic() - worker_start_time)

            if session_initialized and analyzer is not None:
                video_name = Path(video_path).name if source_type == "video" else None
                try:
                    session_id = save_session(
                        repetitions=analyzer.counter,
                        duration_seconds=duration,
                        source_type=source_type,
                        video_name=video_name,
                        exercise=exercise,
                    )
                    print(f"Session #{session_id} saved successfully!")
                except Exception as save_error:
                    with self.data_lock:
                        self.error_message = f"Database error: {save_error}"
                        self.app_status = "Error"

            with self.data_lock:
                self.session_elapsed = duration
                self.session_start = None
                if self.app_status != "Error":
                    self.app_status = "Stopped"

    # ========================================================
    # POSE DRAWING
    # ========================================================

    def draw_pose(self, frame, landmarks):
        height, width, _ = frame.shape
        connections = [
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
            (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
        ]
        for start, end in connections:
            point_a, point_b = landmarks[start], landmarks[end]
            if point_a.visibility > 0.5 and point_b.visibility > 0.5:
                x1, y1 = int(point_a.x * width), int(point_a.y * height)
                x2, y2 = int(point_b.x * width), int(point_b.y * height)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for landmark in landmarks:
            if landmark.visibility > 0.5:
                x, y = int(landmark.x * width), int(landmark.y * height)
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    # ========================================================
    # STOP / RESET
    # ========================================================

    def stop_camera(self):
        self.stop_event.set()

    def reset_counter(self):
        active = (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
            and self.app_status in ("Running", "Starting")
        )
        initial_stage = "CLOSED" if self.exercise_var.get() == "Jumping Jacks" else "UP"

        if active:
            self.reset_event.set()
            self.session_start = time.monotonic()
            self.session_elapsed = 0.0
            with self.data_lock:
                self.latest_results = {
                    "counter": 0, "incorrect_counter": 0, "total_attempts": 0,
                    "stage": initial_stage, "angle": 0,
                    "feedback": "Counter reset", "feedback_type": "info",
                }
        else:
            self.reset_event.clear()
            self.session_start = None
            self.session_elapsed = 0.0
            with self.data_lock:
                self.latest_results = {
                    "counter": 0, "incorrect_counter": 0, "total_attempts": 0,
                    "stage": initial_stage, "angle": 0,
                    "feedback": "Press START or OPEN VIDEO to begin",
                    "feedback_type": "info",
                }
                self.latest_frame = None
                self.error_message = ""
                self.app_status = "Ready"
            self.duration_value.configure(text="00:00")
            self.video_label.configure(
                image=None,
                text="Camera is not running\n\nPress START to activate"
            )
            self.video_image = None

    # ========================================================
    # GUI REFRESH
    # ========================================================

    def update_interface(self):
        with self.data_lock:
            frame = self.latest_frame
            results = self.latest_results.copy()
            status = self.app_status
            error = self.error_message

        if status == "Running":
            self.status_label.configure(text="● LIVE", text_color=GREEN)
            self.camera_mode_label.configure(text="POSE TRACKING ACTIVE", text_color=GREEN)
        elif status == "Error":
            self.status_label.configure(text="● ERROR", text_color="#FB7185")
            self.camera_mode_label.configure(text="CHECK CAMERA / VIDEO", text_color="#FB7185")
        elif status == "Starting":
            self.status_label.configure(text="● STARTING", text_color="#FBBF24")
            self.camera_mode_label.configure(text="INITIALIZING POSE MODEL", text_color="#FBBF24")
        else:
            self.status_label.configure(text="● READY", text_color=GREEN)
            self.camera_mode_label.configure(text="POSE DETECTION READY", text_color="#7F93B2")

        active = status in ("Running", "Starting")
        self.start_button.configure(state="disabled" if active else "normal")
        self.stop_button.configure(state="normal" if active else "disabled")
        self.video_button.configure(state="disabled" if active else "normal")
        self.exercise_menu.configure(state="disabled" if active else "normal")

        selected = self.exercise_var.get()
        angle_titles = {
            "Squat": "KNEE ANGLE",
            "Push-up": "ELBOW ANGLE",
            "Jumping Jacks": "ARM ANGLE",
        }
        hints = {
            "Squat": "Tip: Stand sideways to the camera so your hip, knee and ankle stay visible.",
            "Push-up": "Tip: Keep your head, shoulders, hips and ankles aligned; a side view works best.",
            "Jumping Jacks": "Tip: Face the camera and keep your full body, including hands and feet, in frame.",
        }
        self.angle_title.configure(text=angle_titles.get(selected, "BODY ANGLE"))
        self.exercise_hint_label.configure(text=hints.get(selected, "Keep your full body visible."))

        self.counter_value.configure(text=str(results.get("counter", 0)))
        self.incorrect_value.configure(text=str(results.get("incorrect_counter", 0)))
        self.attempts_value.configure(text=str(results.get("total_attempts", 0)))
        self.angle_value.configure(text=f"{int(results.get('angle', 0) or 0)}°")
        self.stage_value.configure(text=str(results.get("stage", "READY")).upper())

        feedback_type = results.get("feedback_type")
        feedback_color = (
            "#EF4444" if feedback_type == "error" else
            "#F59E0B" if feedback_type == "warning" else
            "#22C55E" if feedback_type == "success" else TEXT
        )
        self.feedback_value.configure(
            text=results.get("feedback", "Waiting for pose feedback"),
            text_color=feedback_color,
        )

        if active and self.session_start is not None:
            elapsed = int(time.monotonic() - self.session_start)
        else:
            elapsed = int(self.session_elapsed)
        self.duration_value.configure(text=f"{elapsed // 60:02d}:{elapsed % 60:02d}")

        if error:
            self.feedback_value.configure(text=f"Error: {error}", text_color="#EF4444")

        if frame is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            self.video_image = ctk.CTkImage(
                light_image=pil_image,
                dark_image=pil_image,
                size=(700, 470),
            )
            self.video_label.configure(image=self.video_image, text="")

        self.after(30, self.update_interface)

    # ========================================================
    # APPLICATION CLOSE
    # ========================================================

    def on_close(self):
        self.stop_event.set()
        self.destroy()


if __name__ == "__main__":
    app = FitVisionApp()
    app.mainloop()
