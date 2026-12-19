# Замеры handwrittenGen · Rank 16 v3

[Вернуться к README](../README.md) · [Тестовые фразы](phrases.txt) · [Скрипт на Python](line.py) · [Код для Android](android_step.cpp)

## Одна строка на двух устройствах

Тестовая строка «Сегодня изучаем движение тела.» содержит 30 символов. Планировщик отвёл 506 точек. В обеих реализациях использованы одинаковые начальный шум (`seed=44`), план, эталон и коэффициент LoRA 0,65. Размер пакета равен 1. Веса LoRA объединены с генератором. После двух прогревов измерены пять последовательных запусков по 8 шагов в FP32. Указано полное время восьми шагов.

| Устройство | 1, мс | 2, мс | 3, мс | 4, мс | 5, мс | Медиана, мс |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 Laptop GPU | 311,72 | 310,73 | 314,42 | 319,28 | 315,98 | **314,42** |
| Xiaomi Pad 7 | 8 195,62 | 7 950,72 | 7 940,80 | 8 003,07 | 7 968,96 | **7 968,96** |

- **ПК** · Windows, NVIDIA GeForce RTX 3060 Laptop GPU, Python 3.12, PyTorch 2.9.1+cu126. TF32 выключен. Для замера вызывается `torch.cuda.synchronize()` до и после восьми шагов.
- **Планшет** · Xiaomi Pad 7, Android 16, ARM64, SM7675, ONNX Runtime 1.20.0. CPU, 4 потока внутри операций, 1 поток между операциями, последовательное исполнение. Инициализация среды и сессии заняла отдельно 518,36 мс.
- **Границы замера** · Включены восемь вызовов модели и передача её состояния между шагами. Данные заранее в памяти. Загрузка весов, планировщик, OCR, вывод файла и USB исключены. На планшете использован отдельный исполняемый файл без интерфейса приложения.
- **Проверка результата** · Для последнего выхода `next_sc` проверены все 1 518 значений, по три на точку. Максимальная абсолютная разница составила 0,0000716 при `atol=rtol=0.001`.

В первой серии до добавления выгрузки результата медианы составили 309,21 мс на RTX 3060 и 7 998,58 мс на Xiaomi Pad 7. В таблице приведена повторная серия с проверкой выходов. Нагрузка, питание, температура и длина фразы влияют на время. Различаются и устройства, и среды исполнения.

### Повторить на ПК

Выполняйте команды из корня проекта в активированном окружении. Для теста на GPU понадобится [PyTorch с CUDA](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -e ".[mobile]"
python -m handwritten_gen.weights
python benchmarks/line.py
```

### Повторить на Android

На ПК подготовьте граф и одинаковые входы. Для этих двух команд видеокарта не нужна. Файл `fixture.bin` содержит количество точек, шум, начальное состояние и шесть массивов плана.

```bash
python -m handwritten_gen.export_mobile models/rank16-v3 models/rank16-v3/best.pt out/mobile
python benchmarks/line.py --fixture out/fixture.bin
```

Для сборки нужны Android NDK r27, `adb` и [onnxruntime-android 1.20.0](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.20.0/onnxruntime-android-1.20.0.aar). Распакуйте AAR как ZIP в `out/ort`. В примере для PowerShell используется компилятор под ARM64 и Android API 28. Подключите планшет по USB и разрешите отладку.

```powershell
$ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\27.0.12077973"
$clang = "$ndk\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android28-clang++.cmd"
$lib = "out/ort/jni/arm64-v8a/libonnxruntime.so"
& $clang -O3 -std=c++17 -static-libstdc++ -Iout/ort/headers benchmarks/android_step.cpp $lib -o out/bench
if ($LASTEXITCODE) { throw "Build failed" }
$remote = "/data/local/tmp/hg-$([guid]::NewGuid().ToString('N'))"
adb shell "mkdir $remote"
if ($LASTEXITCODE) { throw "Cannot create benchmark directory" }
adb push out/bench $lib out/mobile/step.onnx out/fixture.bin "$remote/"
if ($LASTEXITCODE) { throw "Transfer failed" }
adb shell "cd $remote && chmod 700 bench && LD_LIBRARY_PATH=. ./bench step.onnx fixture.bin 4 5"
if ($LASTEXITCODE) { throw "Benchmark failed" }
adb pull "$remote/result.bin" out/result.bin
if ($LASTEXITCODE) { throw "Cannot retrieve result" }
adb shell "cd $remote && rm ./bench ./libonnxruntime.so ./step.onnx ./fixture.bin ./result.bin && cd .. && rmdir $remote"
```

На компьютере с CUDA сравните выходы обеих реализаций. Команда повторно измерит время на GPU.

```bash
python benchmarks/line.py --compare out/result.bin
```

## Полная заметка на RTX 3060 Laptop

Для [семи строк про площадь круга](../examples/note.txt) каждый раз запускался новый процесс. Базовые веса уже находились на диске. Использованы 20 шагов и 6 вариантов на строку. Во всех трёх запусках распознаватель прочитал 7 из 7 строк без повторной группы попыток. Во всех файлах `.xnote` координаты 9 690 точек совпали с [примером](../examples/note.xnote).

| Таймер | 1, с | 2, с | 3, с | Медиана, с |
| --- | ---: | ---: | ---: | ---: |
| От загрузки модели до экспорта, `readback.json` | 12,04 | 11,89 | 13,93 | **12,04** |
| От запуска Python до выхода из процесса | 14,171 | 13,941 | 15,968 | **14,171** |

Внутренний таймер стартует перед `load_writer` и останавливается после `export_note`. Внешний дополнительно включает запуск Python, импорт библиотек, запись отчёта и завершение процесса. Каталоги результатов должны быть новыми или пустыми.

```powershell
1..3 | ForEach-Object {
    $out = "out/note-$_"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    python -m handwritten_gen.write examples/note.txt $out --data models/rank16-v3 --adapter models/rank16-v3/best.pt --keep-lines --attempts 6 --seed 44
    $timer.Stop()
    if ($LASTEXITCODE) { throw "Generation failed" }
    $report = Get-Content -Raw -Encoding utf8 "$out/readback.json" | ConvertFrom-Json
    [PSCustomObject]@{ Run = $_; ProcessSeconds = $timer.Elapsed.TotalSeconds; WriterSeconds = $report.seconds }
}
```

## Проверка распознавания

В [списке фраз](phrases.txt) три группы по 12 строк. Сравнение учитывает регистр, пробелы, «ё» и пунктуацию. Оба режима запускались на ПК. В тесте на 8 шагов использовался первый из трёх вариантов, начальное значение 514908. В режиме записи взят выбранный вариант из шести, начальное значение 962805. Для каждой следующей строки значение увеличивалось на единицу. При несовпадении разрешена повторная группа попыток.

```bash
python -m handwritten_gen.write benchmarks/phrases.txt out/quality --data models/rank16-v3 --adapter models/rank16-v3/best.pt --keep-lines --attempts 6 --seed 962805
```

Для сравнения режимов запустите [проверку](quality.py). Она сверит фразы, адаптер и параметры запуска с отчётом, сгенерирует быстрые варианты и выведет число совпадений по группам.

```bash
python benchmarks/quality.py out/quality/readback.json
```

Из-за разных настроек и начального шума по этим результатам нельзя выделить вклад одного только числа шагов. Встроенный распознаватель участвует и в отборе вариантов. Для оценки похожести почерка предусмотрено [слепое сравнение](../docs/training.md#сравнение).
