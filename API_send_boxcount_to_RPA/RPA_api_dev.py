import requests

#cert_path = r"C:\Users\sesa655336\PycharmProjects\IDS\pki-it-root.crt"

# Step 1: Get access token
token_url = " https://cloud.uipath.com/identity_/connect/token"
token_data = {
    "grant_type": "client_credentials",
    "client_id": "7bc5c5e8-a59e-4aff-b52d-10b545b112e5",
    "client_secret": "J$zX$oMV%r*x%Yph7T@(H3!p1LKOd^ML8YXGB~j0_aQET1_d?0!bv2GxAo5WbdzC",
    "scope": "OR.Queues.Read OR.Queues.Write"
}

token_response = requests.post(token_url, data=token_data, verify=False)
token_response.raise_for_status()
access_token = token_response.json().get("access_token")
print("Access Token:", access_token)

# Step 2: Add Queue Item
queue_url = "https://cloud.uipath.com/SEGlobal/SG_DEV/orchestrator_/odata/Queues/UiPathODataSvc.AddQueueItem"
headers = {
    "Authorization": f"Bearer {access_token}",
    "X-UIPATH-OrganizationUnitId": "898307"
}
# payload for adding a queue item
payload = {
    "itemData": {
        "Name": "Creating_SAP_Shipping_order_queues",
        "SpecificContent": {
            "lex_id": "1001",
            "UPC": "UPC2",
            "Count":"40",
            "Printer": "USFL"
        }
    }
}


queue_response = requests.post(queue_url, json=payload, headers=headers,verify=False)
print("Queue Response:", queue_response.status_code)
print(queue_response.json())
