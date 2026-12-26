# Tesla V100-SXM2: Native PMGR и Auto Tune HBM2

Ветка `gv100-sxm2/full` содержит драйвер и совместимую версию `nvdriver-tune`.
Собирать их нужно из одного снимка. Ветка экспериментальная, для Linux x86-64.

```bash
git clone --single-branch --branch gv100-sxm2/full https://github.com/G-R-U-G-E-R/nvdriver.git
cd nvdriver
git rev-parse HEAD
```

## Что входит

- [Драйвер #3157](https://github.com/nvdriver/nvdriver/pull/3157), `8b30d355`: Native PMGR управляет лимитом мощности и частотами на фиксированном напряжении. Rail Boost меняет частоту ядра в пределах разрешённого потолка.
- [Тюнер #2612](https://github.com/nvdriver/nvdriver/pull/2612), `2098cb05`: проверяет HBM2 последовательно, отдельным процессом CUDA на каждой ступени. Учитывает историю ошибок конкретной карты по UUID или DSN.
- Поддержка NVLink из основной ветки. Перед изменением частоты драйвер проверяет, что другие клиенты, включая соседние GPU, не используют память. Проверки ECC, температуры и фактической частоты остаются активными.

База — `nvdriver/nvdriver` на `b88d271f`. Это снимок двух черновых PR. Он не включает более поздние изменения `master`, в частности [ограничение мощности по температуре HBM](https://github.com/nvdriver/nvdriver/pull/3126). Порог 70 °C в этом режиме относится к контрольной температуре GPU, а не к температуре самой HBM.

## Совместимость

Режим Native PMGR проверяет пассивное охлаждение, версию VBIOS и структуру таблиц PG503. Совпадения объёма памяти недостаточно. Параметры из этой инструкции предназначены для следующих вариантов:

| Tesla V100-SXM2 | PCI ID | VBIOS | Диапазон Power Limit |
|---|---|---|---|
| 16 ГиБ | `10de:1db1` | `88.00.13.00.02` | 100–300 Вт |
| 32 ГиБ | `10de:1db5` | `88.00.80.00.01` | 150–300 Вт |

## Сборка без загрузки модуля

Установите [зависимости для своей системы, заголовки ядра и rustup](INSTALL.md). В репозитории закреплён Rust 1.100.0. Для работы на GPU понадобятся совместимые NVIDIA userspace, CUDA, NVML и [прошивка GV100](INSTALL.md#volta-gv100-on-bare-metal) из соответствующего пакета NVIDIA.

Из корня репозитория выполните:

```bash
python3 tools/install_preflight.py
rustup target add x86_64-unknown-none
rustup component add llvm-tools-preview
export NM="$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-nm"
cargo test --locked -p nvdriver-tune
cargo test --locked -p nv-rs-core --lib sxm2
make -j2 modules
cargo build --locked --release -p nvdriver-tune
```

Основные файлы: `kernel-open/nvidia_rs.ko` и `target/release/nvdriver-tune`. Если нужны мосты для штатных UVM и modeset, укажите **точную** версию установленного `nvidia-modeset.ko`. Пример для лабораторной конфигурации 580.196.07:

```bash
make -j2 uvm-bridge modeset-bridge TARGET_STOCK_ABI=580 NV_RS_MODESET_RELEASE=580.196.07
bash tools/validate_all.sh --offline
```

Перед загрузкой проверьте результаты. На предыдущей базе при полной проверке возникали ошибки `test_parity_ledger` по NVKMS и GP104, воспроизводимые и на чистой базе. Полный цикл проверок и аппаратный прогон именно этого объединённого снимка не подтверждены.

## Настройка

Для первого испытания используйте изолированную ВМ с пробросом GPU и отдельной консолью. Подготовьте [возврат к рабочему драйверу](INSTALL.md#rolling-back--uninstalling) и сохраните текущие настройки и профили. Изменение частоты может привести к зависанию. Не переключайте драйвер под нагрузкой.

1. Узнайте полные PCI-адреса карт командой `lspci -Dnn -d 10de:`. В примере ниже замените `0000:03:00.0` в **обоих** параметрах на свой адрес.
2. При [установке](INSTALL.md#step-4--build--install) используйте следующие параметры `nvidia_rs`. Для `MODPROBE_ARGS` нужна только часть **после** `options nvidia_rs`. Не добавляйте вторую строку с конфликтующими параметрами. Установщик может выгружать текущий драйвер и сразу загружать новый.

```text
options nvidia_rs runtime_engines=1 pci_target=0000:03:00.0 gv100_native_pmgr=1 gv100_hbm_trial_bdf=0000:03:00.0 v100_p0_gpc_ndiv=172 v100_p0_volt_uv=0 v100_pmu_volt=0 v100_pmu_power=0 idle_pstate=0 enable_resizable_bar=0 nvlink=1
```

3. Для нескольких карт задайте списки полных адресов через запятые без пробелов. `pci_target` выбирает устройства драйвера, а `gv100_hbm_trial_bdf` — от одной до четырёх карт в порядке проверки. Не используйте `*`. Для работы без испытаний памяти опустите `gv100_hbm_trial_bdf`.
4. `v100_p0_gpc_ndiv=172` задаёт потолок 1290 МГц. Не задавайте `v100_hbm_ndiv` даже равным нулю и не задавайте соответствующую запись `v100_hbm_ndiv_map`: ручная настройка блокирует Auto Tune. Не запускайте `watch`, службу тюнера или панель управления частотами одновременно с калибровкой. При `NVDRIVER_AUTO_TUNE=0` в окружении или в `/etc/default/nvdriver-tune` калибровка отключена.

## Проверка и калибровка

После загрузки убедитесь, что в журнале нет Oops, Xid или PMU HALT и что нет зависших потоков драйвера. Остановите GPU-клиенты и мониторинг. На свежей загрузке первое открытие устройства запускает рабочий поток. Выполняйте команды по одной, проверяя результат каждой:

```bash
timeout 30s nvidia-smi --query-gpu=pci.bus_id,uuid,clocks.current.memory,temperature.gpu,power.limit,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv
sudo timeout 10s ./target/release/nvdriver-tune status
sudo timeout 15s ./target/release/nvdriver-tune calibrate --hbm-only --gpu all --dry-run
```

Ожидаются заводские 877/878 МГц, ECC 0/0, `mode=sxm2-rail`, `hbm_policy=trial-ready`, `live_hbm_ndiv=65`, `busy=false` и только выбранные карты в плане. При таймауте, потере связи, ошибках или температуре GPU от 70 °C остановитесь. Не повторяйте запрос с неизвестным результатом.

Если план подходит и вы готовы к испытанию, запустите **один раз**:

```bash
sudo timeout 380s ./target/release/nvdriver-tune calibrate --hbm-only --gpu all
```

После успеха повторите `status` и проверку NVML. Сверьте `hbm_policy=trial-confirmed`, `live_hbm_ndiv` и `hbm_ndiv`, частоты и ECC. `status=unprofiled` может относиться к ядру, когда его потолок задан вручную. Профили хранятся в `/var/lib/nvdriver/profiles-sxm2.conf`. После перезагрузки тюнер не применяет выбранную частоту памяти автоматически. Для существующих профилей и восстановления см. [подробности протокола](AUTO_TUNE.md#experimental-native-pmgr-memory-trials-sd-271).

## Результаты испытания более ранней сборки

[Отчёт #3095](https://github.com/nvdriver/nvdriver/issues/3095) относится к дереву `1d64813968efc48c2a5babe23401ed424755cbc3` до переноса на новую базу. Ubuntu 22.04, Linux `6.8.0-163-generic`, NVIDIA userspace 580.196.07, NVLink включён, Power Limit 300 Вт на карту.

| Карты | Проверенные частоты HBM2, МГц | Итог, МГц | ECC после запуска сервисов |
|---|---|---:|---|
| 2 × 16 ГиБ | 877,5 → 945 → 999 → 1053 → 1080 → 1107 | 1107 | 0/0 на каждой |
| 2 × 32 ГиБ | 877,5 → 945 → 999 → 1053 → 1080 → 1107 | 1107 | 0/0 на каждой |

Пройдены 24 короткие пробы записи и проверки данных, журнал подтвердил 20 переходов. После восстановления сервисов температура GPU составила 41–45 °C. Тюнер выбрал последнюю прошедшую ступень. Это не измерение максимальной производительности или длительной стабильности. В более ранних длительных испытаниях SDXL на этих 16-ГиБ картах выше 999 МГц возникали исправимые ошибки ECC.
