# Electronic Sales Analytics

Публичный интерактивный дашборд на Streamlit.

## Запуск локально (необязательно)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Публикация без привязки к личному компьютеру
1. Создайте/откройте публичный GitHub-репозиторий.
2. Загрузите в корень репозитория `app.py`, `requirements.txt`, `README.md` и папку `.streamlit`.
3. Откройте https://share.streamlit.io/ и войдите через GitHub.
4. Нажмите **Create app**, выберите репозиторий, ветку `main` и файл `app.py`.
5. Нажмите **Deploy**. После публикации Streamlit выдаст веб-ссылку.

Приложение загружает CSV напрямую из публичного GitHub raw URL. Если источник недоступен, предусмотрена ручная загрузка CSV через интерфейс.
