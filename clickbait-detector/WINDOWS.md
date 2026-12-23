# Clickbait Detector на Windows

Модель оценивает **англоязычные заголовки**. Для запуска на CPU достаточно VS Code и терминала PowerShell. Docker, Triton и отдельный сервер MLflow для этого режима не нужны.

## Быстрый запуск из терминала Ubuntu (WSL) в VS Code

Если в VS Code открыта общая папка `mlops`, откройте терминал Ubuntu и перейдите в каталог проекта.

```bash
if type deactivate >/dev/null 2>&1; then deactivate; fi
cd /mnt/d/msai/mlops/clickbait-detector
uv.exe run --locked clickbait predict "You Won't Believe What These 17 Cats Did"
uv.exe run --locked clickbait infer
```

Здесь `uv.exe` запускает Windows-версию Python в локальной `.venv` проекта. Активация окружения не нужна. Команда `uv` без расширения в Ubuntu может запустить Linux-версию и пересоздать окружение. Если `uv.exe` не находится, используйте `./.venv/Scripts/clickbait.exe predict "Central bank raises interest rates"`.

Для повторного обучения на процессоре после перехода в папку проекта выполните следующую команду. Она обновит локальные веса, словарь и графики.

```bash
uv.exe run --locked clickbait train training.accelerator=cpu training.num_workers=0 logging.tracking_uri=sqlite:///mlflow.db logging.plots_dir=outputs/plots
```

Если `git rev-parse --show-toplevel` показывает корень общего репозитория `mlops` и вы хотите добавить детектор именно в него, пропустите инструкции по созданию нового репозитория в разделах 2 и 4. Сначала проверьте текущую ветку и список файлов для коммита.

```bash
git status -sb
git add -- .
git diff --cached --name-only
```

Убедитесь, что все выбранные файлы относятся к проекту. Для публикации на уже настроенном `origin` выполните `git commit -m "Add clickbait detector"`, затем `git push` после проверки адреса репозитория и ветки.

## 1. Откройте проект

В VS Code выберите **File → Open Folder** и укажите папку, где вместе лежат `pyproject.toml`, `uv.lock` и `clickbait_detector`. Откройте **Terminal → New Terminal**. Все команды ниже выполняйте из этой папки в PowerShell.

Если в папке уже есть `.venv`, `models/clickbait_classifier.onnx` и `models/vocab.json`, переходите сразу к разделу 3.

## 2. Установите зависимости и обучите модель с нуля

Для чистой копии понадобятся Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Git для Windows](https://git-scm.com/install/windows) и доступ к интернету. Проверьте инструменты.

```powershell
python --version
uv --version
git --version
```

Если отсутствует `uv`, установите его командой `python -m pip install uv`. Если отсутствует Git, выполните `winget install --id Git.Git -e --source winget`. После установки перезапустите VS Code.

Только для распакованного архива без собственной папки `.git` выполните `git init -b main`. При клонировании через Git этот шаг уже выполнен. Проверьте, что `git rev-parse --show-toplevel` показывает корень именно этого проекта.

```powershell
uv sync --locked --python 3.12
uv run --locked dvc remote modify --local data-storage url .dvc/storage/data
uv run --locked dvc remote modify --local models-storage url .dvc/storage/models
uv run --locked clickbait download
```

При первой загрузке возможно предупреждение `DVC pull ... failed`. Пока локальное хранилище пусто, программа скачивает данные из открытого репозитория. Дождитесь появления файлов `data/raw/clickbait.txt` и `data/raw/not_clickbait.txt`. Параметр `--local` сохраняет пути в исключённом из Git файле `.dvc/config.local`.

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "6"
uv run --locked clickbait train training.accelerator=cpu training.num_workers=0 logging.tracking_uri=sqlite:///mlflow.db logging.plots_dir=outputs/plots
```

Обучение занимает пять эпох. По завершении программа сохраняет лучшую модель в `models/checkpoints/best.ckpt`, экспортирует её в ONNX и проверяет совпадение прогнозов. Графики этого запуска будут в `outputs/plots`, журнал эксперимента в `mlflow.db`. Повторное обучение обновит локальные файлы модели.

## 3. Проверьте заголовок

В VS Code установите расширения Microsoft **Python** и **Python Debugger**, если они ещё не установлены. Нажмите **Ctrl+Shift+P**, выполните [Python: Select Interpreter](https://code.visualstudio.com/docs/python/environments#_select-an-environment) и выберите `.venv\Scripts\python.exe` из проекта.

Откройте **Run and Debug** клавишами **Ctrl+Shift+D**, выберите **Проверить заголовок** и нажмите **Ctrl+F5**. Введите английский заголовок. Результат появится в терминале. Там же можно запустить команды вручную без активации окружения.

```powershell
uv run --locked clickbait predict "You Won't Believe What These 17 Cats Did"
uv run --locked clickbait predict "Central bank raises interest rates"
uv run --locked clickbait infer
```

Поле `label` содержит ответ модели. Метка `clickbait` означает кликбейт, `not_clickbait` — обычный заголовок. В `probabilities` указаны оценки обеих категорий. Команда `infer` оценивает модель на тестовой выборке и записывает ответы в `outputs/test_predictions.csv`.

## 4. Опубликуйте проект на GitHub

Проверьте корень проекта и адреса удалённых репозиториев. Для новой публикации ожидается пустой вывод `git remote -v`.

```powershell
git rev-parse --show-toplevel
git remote -v
git status --short
```

Если имя и почта ещё не настроены, замените значения в кавычках на свои. Можно использовать свой адрес `noreply` из [настроек почты GitHub](https://github.com/settings/emails). Команды действуют только в этом репозитории. [Как GitHub связывает коммиты с аккаунтом](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address#setting-your-email-address-for-a-single-repository).

```powershell
git config user.name "Ваше имя"
git config user.email "Ваш адрес из GitHub"
git add .
git diff --cached --name-only
```

В списке должны быть код, конфигурации, `data/raw.dvc`, `pyproject.toml` и `uv.lock`. Убедитесь, что там нет `.venv`, `.env`, `data/raw/`, `models/`, `.dvc/storage/`, `mlflow.db`, логов или личных файлов. После проверки создайте коммит.

```powershell
git commit -m "Add clickbait detector and VS Code launch profiles"
```

Для **нового** репозитория нажмите **Ctrl+Shift+P → [Publish to GitHub](https://code.visualstudio.com/docs/sourcecontrol/repos-remotes#_publish-to-github)**. Войдите в GitHub, укажите свободное имя, например `clickbait-detector`, и выберите **Private** или **Public**. Проверьте на GitHub, что в корне видны `README.md`, `clickbait_detector/` и `configs/`.

Если вы **уже создали пустой репозиторий** на GitHub и `origin` отсутствует, вместо публикации через меню скопируйте его HTTPS-адрес. Замените пример в первой строке.

```powershell
git remote add origin https://github.com/YOUR-LOGIN/clickbait-detector.git
git push -u origin main
```

Для дальнейших изменений используйте `git add .`, проверьте `git diff --cached --stat`, затем выполните `git commit -m "Описание изменений"` и `git push`.

GitHub получит исходный код и инструкции. После клонирования на другом компьютере повторите раздел 2, чтобы получить веса модели. Команда `clickbait push_models` в приведённой конфигурации копирует модель в локальное хранилище DVC на том же диске.

## Особенность исходного ZIP

В исходном архиве папка `triton` мешает импорту PyTorch на Windows. В этой версии она называется `triton_server`. Пути обновлены в конфигурации экспорта, Docker Compose, скрипте TensorRT и правилах исключений. Если возникает `module 'triton' has no attribute 'language'`, проверьте, что открыли исправленную папку и в её корне не осталось старой папки `triton`.
