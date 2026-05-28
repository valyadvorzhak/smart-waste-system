const mqtt = require('mqtt');
const https = require('https');

const client = mqtt.connect('mqtt://waste-mqtt-broker:1883');
const TOPIC = 'waste/alerts';

const TELEGRAM_TOKEN = '8640299509:AAEI-k0Tde4bh0-f8Z4W7H8-ri4Xy0O31Xk';
const CHAT_ID = '118507752';

function sendTelegramMessage(text) {
    const url = `https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage?chat_id=${CHAT_ID}&text=${encodeURIComponent(text)}`;

    https.get(url, (res) => {
        if (res.statusCode === 200) {
            console.log('📱 ✅ Повідомлення успішно доставлено в Telegram!');
        } else {
            console.log(`📱 ❌ Помилка Telegram. Статус код: ${res.statusCode}`);
        }
    }).on('error', (e) => {
        console.error('📱 ❌ Помилка мережі:', e);
    });
}

client.on('connect', () => {
    console.log('✅ Мікросервіс сповіщень успішно підключено до MQTT Broker!');
    client.subscribe(TOPIC, (err) => {
        if (!err) {
            console.log(`Очікую на повідомлення в топіку: ${TOPIC}`);
        }
    });
});

client.on('message', (topic, message) => {
    const alertData = JSON.parse(message.toString());

    console.log('\n=========================================');
    console.log('🚨 НОВЕ СПОВІЩЕННЯ ВІД PYTHON!');
    console.log(`Номер баку: ${alertData.bin_id}`);
    console.log(`Повідомлення: ${alertData.message}`);
    console.log('Відправляємо повідомлення в Telegram...');

    const telegramText = `🚨 СИГНАЛ ТРИВОГИ!\n\n🗑 Бак №${alertData.bin_id}\n📝 Деталі: ${alertData.message}\n⏰ Час: ${new Date().toLocaleString()}`;

    sendTelegramMessage(telegramText);
    console.log('=========================================\n');
});