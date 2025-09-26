import flet as ft
import cv2
from ultralytics import YOLO
import random
import threading
import base64
import queue

# Загрузка модели
model = YOLO(r'C:\Users\HomeComp\Desktop\archive\last.pt')
model.fuse()

# Очередь кадров
frame_queue = queue.Queue()

# функция обработки видео
def process_video_source(source):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        frame_queue.put(None)
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            iou=0.25,
            conf=0.25,
            persist=True,
            imgsz=640,
            verbose=False,
            tracker=r"C:\Users\HomeComp\Desktop\archive\bytetrack.yaml"
        )

        if results[0].boxes.xyxy is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(boxes, classes, confidences):
                if conf < 0.2:
                    continue

                class_name = model.names[cls_id]
                label = f"{class_name}: {conf * 100:.1f}%"

                random.seed(int(cls_id))
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        _, img = cv2.imencode('.jpg', cv2.resize(frame, (640, 480)))
        frame_queue.put(img.tobytes())

    cap.release()
    frame_queue.put(None)

# GUI
def main(page: ft.Page):
    page.title = "PyroWatch"
    page.theme_mode = 'dark'
    page.window_width = 800
    page.window_height = 600

    result_text = ft.Text(size=18)
    video_image = ft.Image(width=640, height=480, fit=ft.ImageFit.CONTAIN)
    live_video_image = ft.Image(width=640, height=480, fit=ft.ImageFit.CONTAIN)
    progress_bar = ft.ProgressBar(visible=False)
    live_progress_bar = ft.ProgressBar(visible=False)

    def update_image(target_image: ft.Image):
        while True:
            img_bytes = frame_queue.get()
            if img_bytes is None:
                break
            target_image.src_base64 = base64.b64encode(img_bytes).decode('utf-8')
            page.update()
            frame_queue.task_done()
        progress_bar.visible = False
        live_progress_bar.visible = False
        page.update()

    def pick_files_result(e: ft.FilePickerResultEvent):
        if e.files:
            file_path = e.files[0].path
            result_text.value = f"Обработка файла: {file_path}"
            progress_bar.visible = True
            page.update()

            threading.Thread(
                target=lambda: process_video_source(file_path),
                daemon=True
            ).start()

            threading.Thread(
                target=lambda: update_image(video_image),
                daemon=True
            ).start()

    file_picker = ft.FilePicker(on_result=pick_files_result)
    page.overlay.append(file_picker)

    # Загрузка файла
    upload_view = ft.View(
        route="/upload",
        controls=[
            ft.AppBar(title=ft.Text("Upload File"), leading=ft.IconButton(ft.icons.ARROW_BACK, on_click=lambda e: page.go("/"))),
            ft.Column([
                ft.ElevatedButton(
                    "Выбрать файл видео",
                    icon=ft.icons.UPLOAD_FILE,
                    on_click=lambda _: file_picker.pick_files(
                        allow_multiple=False,
                        allowed_extensions=["mp4", "avi", "mov"]
                    ),
                    width=200
                ),
                result_text,
                video_image,
                progress_bar
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        ]
    )

    # Прямой эфир
    def start_live_stream(e):
        live_progress_bar.visible = True
        page.update()

        threading.Thread(
            target=lambda: process_video_source(0),  # 0 — вебкамера
            daemon=True
        ).start()

        threading.Thread(
            target=lambda: update_image(live_video_image),
            daemon=True
        ).start()

    live_view = ft.View(
        route="/live",
        controls=[
            ft.AppBar(title=ft.Text("Прямой эфир"), leading=ft.IconButton(ft.icons.ARROW_BACK, on_click=lambda e: page.go("/"))),
            ft.Column([
                ft.ElevatedButton("▶️ Запустить прямой эфир", on_click=start_live_stream),
                live_video_image,
                live_progress_bar
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        ]
    )

    # Главный экран
    main_view = ft.View(
        route="/",
        controls=[
            ft.Text("PyroWatch - Детекция пожаров", size=32, weight="bold"),
            ft.Row([
                ft.ElevatedButton("🎥 Прямой эфир", on_click=lambda e: page.go("/live"), style=ft.ButtonStyle(padding=20)),
                ft.ElevatedButton("📁 Загрузить файл", on_click=lambda e: page.go("/upload"), style=ft.ButtonStyle(padding=20))
            ], alignment=ft.MainAxisAlignment.CENTER, spacing=30)
        ],
        vertical_alignment=ft.MainAxisAlignment.CENTER
    )

    def route_change(route):
        page.views.clear()
        if page.route == "/":
            page.views.append(main_view)
        elif page.route == "/upload":
            page.views.append(upload_view)
        elif page.route == "/live":
            page.views.append(live_view)
        page.update()

    page.on_route_change = route_change
    page.go("/")

ft.app(target=main)
