import cv2
import numpy as np
import os
from pathlib import Path
import torch
import warnings

# Подавление предупреждений
warnings.filterwarnings('ignore')

# Импорт MobileSAM
try:
    from segment_anything import SamPredictor
    from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator

    print("✓ MobileSAM и Segment Anything успешно импортированы")
except ImportError as e:
    print(f"✗ Ошибка импорта: {e}")
    print("Убедитесь, что установлены все зависимости:")
    print("pip install timm PyYAML einops")
    print("pip install git+https://github.com/facebookresearch/segment-anything.git")
    print("pip install git+https://github.com/ChaoningZhang/MobileSAM.git")
    exit()


class MobileSAMInteractiveApp:
    def __init__(self, image_folder):
        self.image_folder = image_folder
        self.images = sorted([f for f in os.listdir(image_folder)
                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

        if not self.images:
            print("Нет изображений в указанной папке!")
            print(f"Поместите изображения в папку: {image_folder}")
            exit()

        self.current_idx = 0
        self.image = None
        self.display_image = None
        self.mask = None
        self.box = None
        self.points = []  # (x, y, label) где label=1 положительная, 0 отрицательная
        self.labels = []

        # Инициализация MobileSAM
        print("Загрузка MobileSAM...")
        self.sam_checkpoint = "weights/mobile_sam.pt"
        self.model_type = "vit_t"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Используется устройство: {self.device}")

        if not os.path.exists(self.sam_checkpoint):
            print(f"✗ Файл весов не найден: {self.sam_checkpoint}")
            print("Пожалуйста, скачайте mobile_sam.pt:")
            print("mkdir -p weights")
            print("wget -P weights/ https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt")
            exit()

        # Загрузка модели MobileSAM
        try:
            self.sam = sam_model_registry[self.model_type](checkpoint=self.sam_checkpoint)
            self.sam.to(device=self.device)
            self.predictor = SamPredictor(self.sam)
            print(f"✓ MobileSAM загружен успешно")
            print(f"  Веса: {self.sam_checkpoint}")
            print(f"  Тип модели: {self.model_type}")
        except Exception as e:
            print(f"✗ Ошибка загрузки MobileSAM: {e}")
            print("Попробуйте переустановить MobileSAM:")
            print("pip uninstall -y mobile-sam")
            print("pip install --force-reinstall git+https://github.com/ChaoningZhang/MobileSAM.git")
            exit()

        # Переменные для взаимодействия
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.temp_box = None

        self.load_image()

    def load_image(self):
        """Загружает текущее изображение"""
        image_path = os.path.join(self.image_folder, self.images[self.current_idx])
        self.image = cv2.imread(image_path)
        if self.image is None:
            print(f"Не удалось загрузить изображение: {image_path}")
            return

        # Конвертируем BGR в RGB для MobileSAM
        self.image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        self.display_image = self.image.copy()
        self.mask = None
        self.box = None
        self.points = []
        self.labels = []
        self.temp_box = None
        print(f"Изображение {self.current_idx + 1}/{len(self.images)}: {self.images[self.current_idx]}")
        print(f"Размер: {self.image.shape[1]}x{self.image.shape[0]}")

    def mouse_callback(self, event, x, y, flags, param):
        """Обработчик событий мыши"""
        # Левая кнопка мыши - отрицательная точка (нет объекта)
        if event == cv2.EVENT_LBUTTONDOWN and not (flags & cv2.EVENT_FLAG_CTRLKEY):
            self.points.append([x, y])
            self.labels.append(0)  # Отрицательная точка
            cv2.circle(self.display_image, (x, y), 8, (0, 0, 255), -1)  # Красный
            cv2.circle(self.display_image, (x, y), 5, (255, 255, 255), -1)
            print(f"Добавлена отрицательная точка [{x}, {y}]")

        # Правая кнопка мыши - положительная точка (есть объект)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.points.append([x, y])
            self.labels.append(1)  # Положительная точка
            cv2.circle(self.display_image, (x, y), 8, (0, 255, 0), -1)  # Зеленый
            cv2.circle(self.display_image, (x, y), 5, (255, 255, 255), -1)
            print(f"Добавлена положительная точка [{x}, {y}]")

        # Ctrl+ЛКМ - рисование прямоугольника
        elif event == cv2.EVENT_LBUTTONDOWN and (flags & cv2.EVENT_FLAG_CTRLKEY):
            self.drawing = True
            self.ix, self.iy = x, y
            print(f"Начало рисования бокса [{x}, {y}]")

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                temp_img = self.image.copy()
                # Отображаем существующие точки
                for (px, py), label in zip(self.points, self.labels):
                    color = (0, 255, 0) if label == 1 else (0, 0, 255)
                    cv2.circle(temp_img, (px, py), 8, color, -1)
                    cv2.circle(temp_img, (px, py), 5, (255, 255, 255), -1)

                # Рисуем временный прямоугольник
                cv2.rectangle(temp_img, (self.ix, self.iy), (x, y), (255, 255, 0), 2)
                self.display_image = temp_img

        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = min(self.ix, x), min(self.iy, y)
            x2, y2 = max(self.ix, x), max(self.iy, y)

            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:  # Минимальный размер
                self.box = [x1, y1, x2, y2]
                self.temp_box = None
                cv2.rectangle(self.display_image, (x1, y1), (x2, y2), (255, 255, 0), 2)
                print(f"Бокс установлен: [{x1}, {y1}, {x2}, {y2}]")
            else:
                self.box = None
                print("Бокс слишком мал, игнорируется")

    def segment_with_sam(self):
        """Сегментация с использованием MobileSAM"""
        if self.image is None:
            print("Изображение не загружено!")
            return

        # Проверяем, есть ли данные для сегментации
        input_points = np.array(self.points) if self.points else None
        input_labels = np.array(self.labels) if self.labels else None
        input_box = np.array(self.box) if self.box else None

        if input_box is None and input_points is None:
            print("⚠ Не указаны ни бокс, ни точки для сегментации!")
            print("  Используйте Ctrl+ЛКМ для рисования бокса или кликните ПКМ/ЛКМ для точек")
            return

        print("Запуск сегментации...")
        if input_box is not None:
            print(f"  Используется бокс: {input_box.tolist()}")
        if input_points is not None:
            print(f"  Используется точек: {len(input_points)}")

        try:
            # Устанавливаем изображение для предиктора (используем RGB)
            self.predictor.set_image(self.image_rgb)

            # Предсказываем маску
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_box,
                multimask_output=True
            )

            # Выбираем маску с наибольшим score
            if len(scores) > 0:
                best_mask_idx = np.argmax(scores)
                self.mask = masks[best_mask_idx]
                score = scores[best_mask_idx]

                # Отображаем результат
                self.display_image = self.image.copy()

                # Отображаем точки
                for (x, y), label in zip(self.points, self.labels):
                    color = (0, 255, 0) if label == 1 else (0, 0, 255)
                    cv2.circle(self.display_image, (x, y), 8, color, -1)
                    cv2.circle(self.display_image, (x, y), 5, (255, 255, 255), -1)

                # Отображаем бокс
                if self.box is not None:
                    x1, y1, x2, y2 = self.box
                    cv2.rectangle(self.display_image, (x1, y1), (x2, y2), (255, 255, 0), 2)

                # Наложение маски (полупрозрачный красный)
                mask_colored = np.zeros_like(self.image)
                mask_colored[self.mask] = [0, 0, 255]  # Красный цвет
                self.display_image = cv2.addWeighted(self.display_image, 0.7, mask_colored, 0.3, 0)

                print(f"✅ Сегментация завершена. Точность: {score:.3f}")
                print(f"   Размер маски: {self.mask.shape}")

            else:
                print("✗ Не удалось получить маски")

        except Exception as e:
            print(f"✗ Ошибка при сегментации: {e}")

    def save_results(self):
        """Сохраняет результаты"""
        if self.image is None or self.mask is None:
            print("⚠ Нет маски для сохранения!")
            print("  Сначала выполните сегментацию (клавиша D)")
            return

        base_name = os.path.splitext(self.images[self.current_idx])[0]
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)

        try:
            # Сохраняем оригинальное изображение с маской
            result_image = self.image.copy()
            mask_colored = np.zeros_like(self.image)
            mask_colored[self.mask] = [0, 0, 255]
            result_image = cv2.addWeighted(result_image, 0.7, mask_colored, 0.3, 0)
            result_path = f"{output_dir}/{base_name}_result.jpg"
            cv2.imwrite(result_path, result_image)

            # Сохраняем чистую маску (белый объект на черном фоне)
            mask_binary = np.uint8(self.mask * 255)
            mask_path = f"{output_dir}/{base_name}_mask.png"
            cv2.imwrite(mask_path, mask_binary)

            print(f"✓ Результаты сохранены:")
            print(f"  {result_path}")
            print(f"  {mask_path}")

            # Сохраняем обрезанный бокс (если есть)
            if self.box is not None:
                x1, y1, x2, y2 = self.box
                cropped_box = self.image[y1:y2, x1:x2]
                box_path = f"{output_dir}/{base_name}_box.jpg"
                cv2.imwrite(box_path, cropped_box)

                # Сохраняем маску в области бокса
                cropped_mask = mask_binary[y1:y2, x1:x2]
                mask_box_path = f"{output_dir}/{base_name}_mask_box.png"
                cv2.imwrite(mask_box_path, cropped_mask)

                print(f"  {box_path}")
                print(f"  {mask_box_path}")

        except Exception as e:
            print(f"✗ Ошибка при сохранении: {e}")

    def reset_selection(self):
        """Сбрасывает выделение"""
        self.display_image = self.image.copy()
        self.mask = None
        self.box = None
        self.points = []
        self.labels = []
        self.temp_box = None
        print("🔄 Выделение сброшено")

    def run(self):
        """Основной цикл приложения"""
        cv2.namedWindow("MobileSAM Interactive")
        cv2.setMouseCallback("MobileSAM Interactive", self.mouse_callback)

        print("\n" + "=" * 60)
        print("ИНСТРУКЦИЯ ПО ИСПОЛЬЗОВАНИЮ".center(60))
        print("=" * 60)
        print("Ctrl+ЛКМ: Рисовать прямоугольник (бокс)")
        print("ЛКМ:      Отрицательная точка (красная) - где НЕТ объекта")
        print("ПКМ:      Положительная точка (зеленая) - где ЕСТЬ объект")
        print("D:        Сегментировать объект")
        print("S:        Сохранить результаты")
        print("Q:        Сбросить выделение")
        print("N:        Следующее изображение")
        print("P:        Предыдущее изображение")
        print("ESC:      Выход")
        print("=" * 60 + "\n")

        while True:
            cv2.imshow("MobileSAM Interactive", self.display_image)
            key = cv2.waitKey(1) & 0xFF

            # Нажата 'd' - сегментация
            if key == ord('d'):
                self.segment_with_sam()

            # Нажата 's' - сохранение
            elif key == ord('s'):
                self.save_results()

            # Нажата 'q' - сброс
            elif key == ord('q'):
                self.reset_selection()

            # Нажата 'n' - следующее изображение
            elif key == ord('n'):
                self.current_idx = (self.current_idx + 1) % len(self.images)
                self.load_image()

            # Нажата 'p' - предыдущее изображение
            elif key == ord('p'):
                self.current_idx = (self.current_idx - 1) % len(self.images)
                self.load_image()

            # ESC - выход
            elif key == 27:
                print("Выход из приложения")
                break

        cv2.destroyAllWindows()


def main():
    # Укажите путь к папке с изображениями
    image_folder = "images"

    if not os.path.exists(image_folder):
        print(f"Создаю папку {image_folder}...")
        os.makedirs(image_folder, exist_ok=True)
        print(f"⚠ Пожалуйста, поместите изображения в папку {image_folder}/")
        print(f"   и перезапустите приложение")

        # Создаем тестовое изображение
        test_image = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (100, 100), (300, 200), (0, 255, 0), -1)
        cv2.putText(test_image, "TEST IMAGE", (120, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(f"{image_folder}/test_image.jpg", test_image)
        print(f"✓ Создано тестовое изображение: {image_folder}/test_image.jpg")
        print("   Запустите приложение снова для работы с тестовым изображением")
        return

    try:
        app = MobileSAMInteractiveApp(image_folder)
        app.run()
    except Exception as e:
        print(f"✗ Критическая ошибка: {e}")
        print("\nВозможные решения:")
        print("1. Проверьте наличие файла mobile_sam.pt в папке weights/")
        print("2. Переустановите MobileSAM:")
        print("   pip uninstall -y mobile-sam segment-anything")
        print("   pip install git+https://github.com/facebookresearch/segment-anything.git")
        print("   pip install git+https://github.com/ChaoningZhang/MobileSAM.git")
        print("3. Проверьте версии зависимостей:")
        print("   pip install timm PyYAML einops")


if __name__ == "__main__":
    main()