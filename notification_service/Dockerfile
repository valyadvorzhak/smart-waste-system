# Використовуємо офіційний образ Node.js
# Використовуємо легку версію Node.js
FROM node:18-alpine

# Створюємо папку для коду всередині контейнера
WORKDIR /app

# Спочатку копіюємо файл з назвами бібліотек і встановлюємо їх
COPY package.json .
RUN npm install

# Потім копіюємо сам код (index.js)
COPY index.js .

# Команда, яка запустить наш сервіс
CMD ["node", "index.js"]