import json
import sys
import time


mode = sys.argv[1]
version = "0.0.0" if mode == "wrong-version" else "4.21.23"
protocol = 1 if mode == "wrong-protocol" else 2
capabilities = ["parse", "options", "transport.images.files"]
if mode == "missing-capability":
    capabilities.remove("transport.images.files")
print(
    json.dumps(
        {
            "ready": True,
            "version": version,
            "protocol": protocol,
            "capabilities": capabilities,
        }
    ),
    flush=True,
)

for line in sys.stdin:
    request = json.loads(line)
    if request.get("cmd") == "quit":
        break
    if mode == "timeout":
        time.sleep(5)
        continue
    if mode == "eof":
        sys.exit(0)
    if mode == "malformed":
        print("not-json", flush=True)
        continue
    response_id = request["id"] + 1 if mode == "wrong-id" else request["id"]
    print(
        json.dumps(
            {
                "id": response_id,
                "rss": 123,
                "result": {
                    "success": True,
                    "fileType": "pdf",
                    "markdown": "# parsed",
                    "blocks": [],
                    "pageCount": 1,
                },
            }
        ),
        flush=True,
    )
