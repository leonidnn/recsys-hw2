# Данные

Некрылов Леонид Николаевич

- [Ссылка из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)
- [Архив с семинара, использованный в опыте](https://www.dropbox.com/s/15mkthbvlturbsz/zen_dataset.tar.gz?dl=1), ссылка из [ноутбука курса](https://github.com/girafe-ai/recsys/blob/25f_msu/seminar_05_ease_recbole/sem05_p1_slim_nn.ipynb).
- SHA-256 скачанного tar.gz: fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3.

Ссылка из задания была временно отключена Dropbox. В архиве с семинара есть те же поля trainRatings/testRatings и itemId/title/content.

Распаковать архив в hw2/data (можно во вложенную папку). Нужны user_ratings.gz и item_meta.gz. Из hw2 выполнить python -m pip install -r requirements.txt и открыть experiments.ipynb. Для запуска с другой директорией данных можно задать переменную ZEN_DATA. Seed, размеры каталогов и списков указаны в ноутбуке, модели обучаются при запуске.