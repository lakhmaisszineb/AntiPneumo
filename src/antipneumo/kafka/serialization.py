import io, json, struct, torch

HEADER = b"ANTIPNEUMO1"

def encode_model_message(payload, state_dict):
    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    payload_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    model_bytes = buffer.getvalue()
    return HEADER + struct.pack("<I", len(payload_bytes)) + payload_bytes + model_bytes

def decode_model_message(data):
    if not data.startswith(HEADER):
        raise ValueError("Invalid AntiPneumo model message")
    offset = len(HEADER)
    metadata_size = struct.unpack("<I", data[offset:offset+4])[0]
    offset += 4
    metadata = json.loads(data[offset:offset+metadata_size].decode("utf-8"))
    offset += metadata_size
    state_dict = torch.load(io.BytesIO(data[offset:]), map_location="cpu", weights_only=True)
    return metadata, state_dict

def json_payload(payload):
    return json.dumps(payload, default=str).encode("utf-8")
