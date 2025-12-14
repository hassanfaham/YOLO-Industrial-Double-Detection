
from fatal_error_handler import install_tkinter_error_hook
install_tkinter_error_hook()

from logger_config import get_logger
logger = get_logger()

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from queue import Queue
import threading
import time
import os
from PIL import ImageTk, Image, ImageFile
import PIL
ImageFile.LOAD_TRUNCATED_IMAGES = True
import cv2
import json
import os
import numpy as np
import time
from collections import OrderedDict
from threading import Lock





class ImageHandler(FileSystemEventHandler):
    def __init__(self, image_queue, debounce_seconds=1.0, max_cache_size=100):
        self.image_queue = image_queue
        self.debounce_seconds = debounce_seconds
        self.max_cache_size = max_cache_size
        self.recent_events = OrderedDict()
        self.lock = Lock()

    def handle_event(self, event):
        path = event.src_path
        now = time.time()

        if event.is_directory or not path.lower().endswith(('.jpg', '.png', '.jpeg')):
            return

        with self.lock:
            self._cleanup_old_entries(now)
            last_time = self.recent_events.get(path)
            if last_time and now - last_time < self.debounce_seconds:
                return 

            self.recent_events[path] = now
            if len(self.recent_events) > self.max_cache_size:
                self.recent_events.popitem(last=False)

        logger.info(f"Image event detected: {path}")
        for attempt in range(5):
            if self.is_image_fully_written(path):
                try:
                    self.image_queue.put(path, block=False)
                    logger.info(f"Image queued for processing: {path}")
                except Exception as e:
                    logger.warning(f"Failed to enqueue image: {e}")
                break
            else:
                logger.warning(f"[{attempt+1}/5] File not ready yet: {path}")
                time.sleep(0.3)
        else:
            logger.error(f"Image was never ready after 5 attempts: {path}")

    def on_created(self, event):
        self.handle_event(event)

    def on_modified(self, event):
        self.handle_event(event)

    def is_image_fully_written(self, path, wait_time=1.0, interval=0.2):
        end_time = time.time() + wait_time
        last_size = -1

        while time.time() < end_time:
            try:
                current_size = os.path.getsize(path)
                if current_size == last_size:
                    with open(path, "rb") as f:
                        f.read()
                    return True
                last_size = current_size
            except OSError:
                pass
            time.sleep(interval)

        return False

    def _cleanup_old_entries(self, now):
        expired_keys = [k for k, t in self.recent_events.items() if now - t > self.debounce_seconds]
        for key in expired_keys:
            del self.recent_events[key]

        

class ProcessingManager:
    def __init__(self, 
                 watch_left_folder_path=None, 
                 watch_right_folder_path=None, 
                 model_path=None, 
                 update_callback=None, 
                 shutdown_event=None, 
                 update_grid_callback=None, 
            ):
        
        self.model_path = model_path
        self.observer = Observer()
        self.keep_processing = True
        self.model = None
        self.update_callback = update_callback
        self.update_batch_callback = update_grid_callback

        self.shutdown_event = shutdown_event
        self.monitoring_started = False
        self.processing_active = False 
        


        try:
            with open("config.json", "r") as config_file:
                config = json.load(config_file)
            self.prediction_parameters = config["prediction_parameters"]
            self.plotting_parameters = config["plotting_parameters"]
            self.status_logic = config["status_logic"]
            self.queue_size = config["queue_size"]

        except Exception as e:
            logger.exception("Failed to load configuration")
            raise

        self.watch_right_folder_path = watch_right_folder_path
        self.watch_left_folder_path = watch_left_folder_path
        self.left_image_queue = Queue(maxsize=self.queue_size)
        self.right_image_queue = Queue(maxsize=self.queue_size)

    def clear_folder(self, folder_to_clear, image_queue):
        if not image_queue.empty():
            logger.warning("Queue is not empty. Skipping folder clearing.")
            return
        
        if self.processing_active:
            logger.warning("Processing is active. Skipping folder clearing.")
            return

        logger.info("Clearing folder and subfolders...")
        success = True
        try:
            for root, dirs, files in os.walk(folder_to_clear):
                for filename in files:
                    file_path = os.path.join(root, filename)
                    if file_path.endswith(('.jpg', '.png', '.jpeg')):
                        os.remove(file_path)
                        print(f"Deleted {file_path}")
                            
        except Exception as e:
            logger.exception(f"Error deleting files in folder '{folder_to_clear}'")
            success = False
        return success

    def load_model(self):
        from ultralytics import YOLO

        try:
                logger.info(f"Initializing YOLO model using the path: {self.model_path}")
                self.model = YOLO(self.model_path)
                logger.info("YOLO model loaded successfully.")

        except Exception as e:
                logger.exception("Failed to load the models")
                raise


    def start_monitoring(self):

        event_handler_left = ImageHandler(self.left_image_queue)
        event_handler_right = ImageHandler(self.right_image_queue)

        self.observer.schedule(event_handler_left, self.watch_left_folder_path, recursive=False)
        self.observer.schedule(event_handler_right, self.watch_right_folder_path, recursive=False)

        self.observer.start()
        logger.info("Started monitoring the folders for new images...")

        threading.Thread(target=lambda:self.monitor_queue(self.watch_left_folder_path, self.left_image_queue), daemon=True).start()
        threading.Thread(target=lambda:self.monitor_queue(self.watch_right_folder_path, self.right_image_queue), daemon=True).start()

    def stop_monitoring(self):
        logger.info("Stopping observer...")

        if self.observer.is_alive():
            self.observer.stop()
            self.observer.join()

        self.keep_processing = False
        self.monitoring_started = False


    def process_image_core(self, image_path):

        self.processing_active = True
        logger.info(f"Processing image: {os.path.basename(image_path)}")

        if not os.path.exists(image_path):
            logger.error(f"Image not found: {image_path}. Skipping processing.")
            return None, "nok"
        
        try:

            image = Image.open(image_path)
            results = self.model.predict(
                    source=image,
                    iou=self.prediction_parameters.get("iou", 0.5),
                    conf=self.prediction_parameters.get("conf", 0.6),
                    classes=self.prediction_parameters.get("classes"),
                    save=False
                )

                
            result = results[0]
            piece_status = None
            predicted_image = None
                
            if hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
                    total_boxes = sum(len(result.boxes) for result in results)

                    if total_boxes == 1:
                        piece_status = "nok"
                    else:

                        for status, keywords in self.status_logic.items():
                            if any(
                                keyword in self.model.names[int(box.cls)].lower()
                                for box in result.boxes
                                for keyword in keywords
                            ):
                                piece_status = status
                                break

                    predicted_image_array = result.plot(
                        conf=self.plotting_parameters.get("show_conf", False),
                        labels=self.plotting_parameters.get("show_labels", True),
                        color_mode="class"
                    )
                    predicted_image_rgb = cv2.cvtColor(predicted_image_array, cv2.COLOR_BGR2RGB)
                    predicted_image = Image.fromarray(predicted_image_rgb)
            else:
                    predicted_image = image
                
            self.processing_active = False
            return predicted_image, piece_status
        
        

        except (OSError, IOError, PIL.UnidentifiedImageError) as e:
            logger.error(f"Error processing image {image_path}: {e}")
            os.remove(image_path)
            return None, "nok"

    def process_images_double(self, display_left_callback, display_right_callback):
        """Process images in double mode."""
        try:
            if self.model is None and not self.shutdown_event.is_set():
                self.load_model()
            while self.keep_processing and not self.shutdown_event.is_set():
                if not self.left_image_queue.empty() and not self.right_image_queue.empty():
                    image_path_left = self.left_image_queue.get()
                    image_path_right = self.right_image_queue.get()
                    predicted_image_left, left_status = self.process_image_core(image_path_left)
                    predicted_image_right, right_status = self.process_image_core(image_path_right)
                    display_left_callback(predicted_image_left)
                    display_right_callback(predicted_image_right)
                    final_status = self.determine_final_status(left_status, right_status)
                    self.update_callback(final_status)

                time.sleep(0.5)
        except Exception as e:
            logger.exception("Unexpected error during image processing in double mode")

    def determine_final_status(self, left_status, right_status):
        if left_status == "nok" or right_status == "nok":
            return "nok"
        elif left_status == "ok" and right_status == "ok":
            return "ok"
        else:
            return "nok"


    def monitor_queue(self, folder_to_watch, image_queue):
        inactivity_start = time.time()
        while self.keep_processing and not self.shutdown_event.is_set():
            if not any(filename.lower().endswith(('.jpg', '.png', '.jpeg')) for filename in os.listdir(folder_to_watch)):
                time.sleep(1)
                continue

            time.sleep(1)

