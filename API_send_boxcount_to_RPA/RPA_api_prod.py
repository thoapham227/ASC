import requests

# cert_path = r"C:\Users\sesa655336\PycharmProjects\IDS\pki-it-root.crt"

# Step 1: Get access token
token_url = "https://rpauipapp.se.com/identity/connect/token"
token_data = {
    "grant_type": "client_credentials",
    "client_id": "8c77cef6-4927-4afa-87a3-89c686e4a186",
    "client_secret": "8(BA_?!IRvzoc!x!"
}

token_response = requests.post(token_url, data=token_data, verify=False)
token_response.raise_for_status()
access_token = token_response.json().get("access_token")
print("Access Token 10 first characters:", access_token[0:10])

# Step 2: Add Queue Item
queue_url = "https://rpauipapp.se.com/odata/Queues/UiPathODataSvc.AddQueueItem"
headers = {
    "Authorization": f"Bearer {access_token}",
    "X-UIPATH-OrganizationUnitId": "14"
}
payload = {
    "itemData": {
        # "Name": "Creating_SAP_Shipping_order_queues",
        # "Name":"GSC\\Creating_SAP_Shipping_order_queues",
        "Name": "GSC\Creating_SAP_Shipping_order_queues",

        "SpecificContent": {
            "SampleKey": "SampleValue"
        }
    }
}
queue_response = requests.post(queue_url, json=payload, headers=headers,verify=False)
print("Queue Response:", queue_response.status_code)
print(queue_response.json())
