from fatal_error_handler import install_tkinter_error_hook
install_tkinter_error_hook()


import customtkinter as ctk
from tkinter import filedialog
from PIL import ImageTk, Image
import os
import json
from threading import Event
from datetime import datetime
import traceback
from logger_config import get_logger
logger = get_logger()

from thread_manager import ThreadManager
from model_manager import ModelManager
from processing_manager import ProcessingManager



import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch.jit")


logo_ico = "resources/images/logo.ico"
logo_light = "resources/images/FastDoc-Light-Mode.png"

text_color_sucesso = '#800080'
button_color_sucesso = '#800080'
button_hover_color_sucesso = '#4B0082'
color_light_grey_button = '#b0a5d8'
dark_grey_button = '#4c4084'
light_blue_color = "#9370DB"
dark_blue_color = "#4B0082"

class TestApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        try:
            with open("config.json", "r") as config_file:
                config = json.load(config_file)
            logger.success("Configuration loaded successfully.")
        except Exception as e:
            logger.exception("Failed to load configuration.")
            raise
        
        initial_model_path = config.get("initial_model_path")  



        self.watch_left_folder_path = config["watch_left_folder_path"]
        self.watch_right_folder_path = config["watch_right_folder_path"]

        self.model_manager = ModelManager(initial_model_path)  
        self.thread_manager = ThreadManager() 

        self.monitoring_started = False
        self.image_doc = None
        self.shutdown_event = Event()
        self.total_components = 0
        self.ok_components = 0
        self.nok_components = 0
        self.total_components_label = None
        self.ok_components_label = None
        self.nok_components_label = None

        self.grid_data = {}

        self.title("Inspection App")
        self.iconbitmap(logo_ico)
        self.geometry(self.center_window(1400, 900))
        self.attributes("-topmost", True)
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("./purple.json")

        self.bind("<Escape>", lambda e: self.exit_app())
        self.protocol("WM_DELETE_WINDOW", self.exit_app)

        self.sidebar_VISIBLE = False

        self.create_widgets()
        self.state("zoomed")
        


        if initial_model_path:
            self.update_model_dropdown()
            self.start_monitoring_and_processing()


    def exit_app(self):
        logger.info("Exiting application and stopping all threads...")
        self.shutdown_event.set()

        try:
            if self.monitoring_started:
                self.processing_manager.stop_monitoring()
        except Exception as e:
            logger.error(f"Error stopping monitoring: {e}")


        try:
            self.thread_manager.join_all_threads()
        except Exception:
            logger.warning("Some threads could not be joined.")

        self.destroy()
        os._exit(0)


    def center_window(self, width, height):
        screen_width, screen_height = self.winfo_screenwidth(), self.winfo_screenheight()
        x_coordinate = (screen_width // 2) - (width // 2)
        y_coordinate = (screen_height // 2) - (height // 2)
        return f"{width}x{height}+{x_coordinate}+{y_coordinate}"

    def create_widgets(self):
        self.sidebar_esq = self.create_sidebar()
        self.tabview1 = self.create_tabs()

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.btn_detection()

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=100, corner_radius=8)
        sidebar.grid(row=0, column=0, sticky="nsw", padx=10, pady=10, rowspan=2)

        self.detection_button = ctk.CTkButton(sidebar, text="Image Detection", command=self.btn_detection,
                                              fg_color=light_blue_color, hover_color=dark_blue_color, width=80)
        self.detection_button.pack(pady=20, padx=10)
        
        ctk.CTkOptionMenu(sidebar, values=["Dark", "Light", "System"], command=self.change_appearance_mode).pack(side="bottom", padx=10, pady=(0, 10))
        ctk.CTkLabel(sidebar, text="Choose the theme:").pack(side="bottom",padx=10, pady=(5, 0))

        return sidebar

    def create_tabs(self):
        return self.create_tab_view_1()

    def create_tab_view_1(self):
        main_frame1 = ctk.CTkFrame(self)
        main_frame1.grid(row=0, column=1, sticky="nsew", padx=10, pady=5)

        main_frame1.grid_rowconfigure(0, weight=0)
        main_frame1.grid_rowconfigure(1, weight=1)
        main_frame1.grid_columnconfigure(0, weight=3)   
        main_frame1.grid_columnconfigure(1, weight=1)  


        self.create_buttons_section(main_frame1)
        self.create_image_section(main_frame1)
        self.create_squares_section(main_frame1)

        return main_frame1

    def create_buttons_section(self, frame):

        self.buttons_frame = ctk.CTkFrame(frame)
        self.buttons_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(5, 5))


        self.buttons_frame.grid_columnconfigure(0, weight=1)
        self.buttons_frame.grid_columnconfigure(1, weight=1)
        self.buttons_frame.grid_columnconfigure(2, weight=2)
        self.buttons_frame.grid_columnconfigure(3, weight=1)
        self.buttons_frame.grid_columnconfigure(4, weight=1)

        self.buttons_frame.grid_rowconfigure(0, weight=1)
        self.buttons_frame.grid_rowconfigure(1, weight=1)

        self.browse_button = ctk.CTkButton(
            self.buttons_frame, text="Upload Model", command=self.upload_model,
            width=100, fg_color=button_color_sucesso, hover_color=button_hover_color_sucesso
        )
        self.browse_button.grid(row=0, column=2, padx=10, pady=5, sticky="n")

        self.model_var = ctk.StringVar(value="No model selected")
        self.model_dropdown = ctk.CTkOptionMenu(
            self.buttons_frame, variable=self.model_var, values=["No models yet"],
            width=150, command=self.select_model
        )
        self.model_dropdown.grid(row=1, column=2, padx=10, pady=5, sticky="n")



    def create_image_section(self, frame):
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=5)
        frame.grid_columnconfigure(0, weight=6)
        frame.grid_columnconfigure(1, weight=4)

        self.image_frame = ctk.CTkFrame(frame)
        self.image_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=(10, 40))

        self.image_frame.grid_columnconfigure(0, weight=1)
        self.image_frame.grid_columnconfigure(1, weight=1)
        self.image_frame.grid_rowconfigure(0, weight=1)
            
        self.canvas_left = ctk.CTkCanvas(self.image_frame, width=400, height=600, bg="#252627")
        self.canvas_left.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)
            
        self.canvas_right = ctk.CTkCanvas(self.image_frame, width=400, height=600, bg="#252627")
        self.canvas_right.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=5)

    def create_squares_section(self, frame):
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        squares_frame = ctk.CTkFrame(frame)
        squares_frame.grid(row=1, column=1, sticky="nsew", padx=(10, 5), pady=(30, 40))
        squares_frame.grid_columnconfigure(0, weight=1)

        for r in range(8):
            squares_frame.grid_rowconfigure(r, weight=1)

        items = [
            ("Total Components", "lightblue"),
            ("Ok", "lightgreen"),
            ("Nok", "lightcoral")
        ]

        row_index = 1
        for label, color in items:
            self.create_square(squares_frame, label, color, row_index)
            row_index += 2

        self.reset_button = ctk.CTkButton(
            squares_frame, text="Reset Count",
            command=self.reset_counters,
            width=120, fg_color="red", hover_color="#FF6347"
        )
        self.reset_button.grid(row=0, column=0, pady=(40, 20), sticky="n")


    def create_square(self, frame, label_text, color, row):
        ctk.CTkLabel(frame, text=label_text).grid(row=row, column=0, padx=10, pady=(10, 5))

        square = ctk.CTkFrame(frame, fg_color=color)
        square.grid(row=row + 1, column=0, padx=10, pady=(0, 40), sticky="nsew")
        square.grid_propagate(False)
        square.configure(width=140, height=120)

        count_label = ctk.CTkLabel(square, text="0000000",
                                anchor="center", text_color="black",
                                font=("Arial", 24))
        count_label.pack(pady=(10, 0))

        percent_label = ctk.CTkLabel(square, text="0%",
                                    anchor="center", text_color="black",
                                    font=("Arial", 16))
        percent_label.pack(pady=(0, 10))

        if label_text == "Total Components":
            self.total_components_label = count_label
            self.total_percent_label = percent_label
        elif label_text == "Ok":
            self.ok_components_label = count_label
            self.ok_percent_label = percent_label
        elif label_text == "Nok":
            self.nok_components_label = count_label
            self.nok_percent_label = percent_label


    def btn_detection(self):
        self.tabview1.tkraise()
        self.update_button_colors(self.detection_button)

    def update_button_colors(self, active_button):
        buttons = [self.detection_button]
        for button in buttons:
            button.configure(fg_color=light_blue_color if button == active_button else color_light_grey_button)

    def change_appearance_mode(self, mode):
        ctk.set_appearance_mode(mode.lower())

    def upload_model(self):
        self.thread_manager.run_in_thread(self.upload_model_task, self.update_model_dropdown)

    def upload_model_task(self):
        model_name = self.model_manager.upload_model()
        if model_name:
            self.model_manager.set_active_model(model_name)

    def update_model_dropdown(self):
        model_names = [model["name"] for model in self.model_manager.models_list]
        self.model_dropdown.configure(values=model_names)
        self.model_var.set(model_names[-1])

    def select_model(self, selected_model):
        logger.info(f"Selected model: {selected_model}")
        self.model_manager.set_active_model(selected_model)

    def start_monitoring_and_processing(self):
        active_model_path = self.model_manager.active_model

        self.processing_manager = ProcessingManager(
                watch_left_folder_path=self.watch_left_folder_path,
                watch_right_folder_path=self.watch_right_folder_path,
                model_path=active_model_path,
                update_callback=self.update_component_counters,
                shutdown_event=self.shutdown_event,
            )
        self.thread_manager.run_in_thread(self.processing_manager.start_monitoring)
        self.thread_manager.run_in_thread(lambda: self.processing_manager.process_images_double(
                display_left_callback=self.display_image_on_left_canvas_callback,
                display_right_callback=self.display_image_on_right_canvas_callback
            ))
        
        self.monitoring_started = True




    def display_image_on_canvas(self, image, canvas):
        try:
            self.original_image = image.copy()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            image_width, image_height = image.size
            image_aspect_ratio = image_width / image_height
            canvas_aspect_ratio = canvas_width / canvas_height
            if canvas_aspect_ratio > image_aspect_ratio:
                new_height = canvas_height
                new_width = int(image_aspect_ratio * new_height)
            else:
                new_width = canvas_width
                new_height = int(new_width / image_aspect_ratio)
            resized_image = image.resize((new_width, new_height), Image.LANCZOS)
            tk_image = ImageTk.PhotoImage(resized_image)
            canvas.image = tk_image
            canvas.delete("all")
            canvas.create_image(canvas_width // 2, canvas_height // 2, image=tk_image, anchor="center")
            

            logger.info("Displayed processed image with bounding boxes.")
        except Exception as e:
            logger.exception("Error displaying image")

    def display_image_callback(self, image):
        self.display_image_on_canvas(image, self.canvas)

    def display_image_on_left_canvas_callback(self, image):
        self.display_image_on_canvas(image, self.canvas_left)

    def display_image_on_right_canvas_callback(self, image):
        self.display_image_on_canvas(image, self.canvas_right)

    def update_component_counters(self, piece_status):
        try:
            self.total_components += 1
            total = self.total_components

            self.total_components_label.configure(text=str(total).zfill(7))

            if piece_status == "nok":
                self.nok_components += 1
                self.nok_components_label.configure(text=str(self.nok_components).zfill(7))
            elif piece_status == "ok":
                self.ok_components += 1
                self.ok_components_label.configure(text=str(self.ok_components).zfill(7))
            else:
                self.nok_components += 1
                self.nok_components_label.configure(text=str(self.nok_components).zfill(7))

            self.update_percentages()

        except Exception:
            logger.exception("Error updating component counters")


    def update_percentages(self):
        total = max(self.total_components, 1)

        ok_pct = (self.ok_components / total) * 100
        nok_pct = (self.nok_components / total) * 100

        self.ok_percent_label.configure(text=f"{ok_pct:.1f}%")
        self.nok_percent_label.configure(text=f"{nok_pct:.1f}%")

        self.total_percent_label.configure(text="100%")



    def reset_counters(self):
        self.total_components = 0
        self.ok_components = 0
        self.nok_components = 0

        self.total_components_label.configure(text="0000000")
        self.ok_components_label.configure(text="0000000")
        self.nok_components_label.configure(text="0000000")

        self.total_percent_label.configure(text="0%")
        self.ok_percent_label.configure(text="0%")
        self.nok_percent_label.configure(text="0%")

        logger.info("All counters and percentages have been reset to zero.")




def start_application():
    try:
        app = TestApp()
        app.mainloop()
    except KeyboardInterrupt:
        try:
            app.exit_app()
        except:
            os._exit(0)
    except Exception as e:
        with open("error_log.txt", "a") as log_file:
            log_file.write("An unexpected error occurred:\n")
            log_file.write(traceback.format_exc())
            log_file.write("\n" + "=" * 50 + "\n")
        logger.critical("An unexpected error occurred. Check 'error_log.txt' for details.")
        os._exit(1)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    start_application()





