from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "https://engineering.case.edu/sites/default/files"

FILES = {
    "normal": [97, 98, 99, 100],

    "inner": [
        105, 106, 107, 108,
        169, 170, 171, 172,
        209, 210, 211, 212
    ],

    "roller": [
        118, 119, 120, 121,
        185, 186, 187, 188,
        222, 223, 224, 225
    ],

    "outer": [
        130, 131, 132, 133,
        197, 198, 199, 200,
        234, 235, 236, 237
    ]
}

ROOT = Path("data/raw/cwru")

downloaded = 0
failed = []

for state, file_ids in FILES.items():
    folder = ROOT / state
    folder.mkdir(parents=True, exist_ok=True)

    for file_id in file_ids:
        destination = folder / f"{file_id}.mat"

        if destination.exists() and destination.stat().st_size > 0:
            print(f"Уже существует: {destination}")
            continue

        url = f"{BASE_URL}/{file_id}.mat"
        request = Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        try:
            with urlopen(request, timeout=60) as response:
                content = response.read()

            if not content.startswith(b"MATLAB"):
                raise ValueError("Получен файл неизвестного формата")

            destination.write_bytes(content)

            downloaded += 1
            print(f"Загружен: {destination}")

        except Exception as error:
            failed.append(file_id)
            print(f"Ошибка загрузки {file_id}.mat: {error}")

print("\nЗагрузка завершена.")
print("Новых файлов:", downloaded)
print("Ошибок:", len(failed))

if failed:
    print("Не удалось загрузить:", failed)
