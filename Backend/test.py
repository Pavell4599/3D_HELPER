import requests

url = "http://127.0.0.1:8001/download-classified"
payload = {
    # ВАЖНО: Укажите реальный путь к вашему 3D-файлу
    "path": r"C:\Users\Матвей\Pictures\photoapparat.stl" 
}

print("Отправляем запрос на сервер...")
response = requests.post(url, json=payload)

if response.status_code == 200:
    # Сохраняем скачанный ZIP в текущую папку
    output_filename = "my_classified_models.zip"
    with open(output_filename, "wb") as f:
        f.write(response.content)
    print(f"Успех! Архив сохранен как: {output_filename}")
else:
    print(f"Ошибка {response.status_code}: {response.text}")