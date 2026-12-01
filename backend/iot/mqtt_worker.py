import os,json,requests,paho.mqtt.client as mqtt
BROKER=os.getenv("MQTT_BROKER","localhost"); PORT=int(os.getenv("MQTT_PORT","1883"))
TOPIC=os.getenv("MQTT_TOPIC","neoml/sensors/#"); API=os.getenv("BACKEND_URL","http://127.0.0.1:5000/api/iot/ingest")
def connected(client,userdata,flags,reason_code,properties=None):
    print("MQTT connected:",reason_code); client.subscribe(TOPIC)
def message(client,userdata,msg):
    try: requests.post(API,json=json.loads(msg.payload.decode()),timeout=5)
    except Exception as e: print("Message error:",e)
client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2); client.on_connect=connected; client.on_message=message
client.connect(BROKER,PORT,60); client.loop_forever()
