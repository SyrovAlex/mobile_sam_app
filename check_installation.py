import sys
import pkg_resources

required_packages = {
    'torch': '2.0.0',
    'torchvision': '0.15.0',
    'opencv-python': '4.8.0',
    'numpy': '1.24.0',
    'matplotlib': '3.7.0',
}

print("Проверка установленных пакетов...")
print("="*50)

all_ok = True
for package, min_version in required_packages.items():
    try:
        installed_version = pkg_resources.get_distribution(package).version
        status = "✓" if pkg_resources.parse_version(installed_version) >= pkg_resources.parse_version(min_version) else "✗"
        print(f"{status} {package:20} {installed_version:10} (требуется: {min_version}+)")
        if status == "✗":
            all_ok = False
    except pkg_resources.DistributionNotFound:
        print(f"✗ {package:20} НЕ УСТАНОВЛЕН")
        all_ok = False

print("="*50)

# Проверка MobileSAM и Segment Anything
try:
    from segment_anything import SamPredictor, sam_model_registry
    print("✓ segment_anything      УСТАНОВЛЕН")
except ImportError as e:
    print(f"✗ segment_anything      ОШИБКА: {e}")
    all_ok = False

try:
    import mobile_sam
    print("✓ mobile_sam            УСТАНОВЛЕН")
except ImportError as e:
    print(f"✗ mobile_sam            ОШИБКА: {e}")
    all_ok = False

print("="*50)
if all_ok:
    print("✅ Все зависимости установлены корректно!")
else:
    print("❌ Есть проблемы с зависимостями")