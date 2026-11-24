The wire format is a length prefix followed by one JSON object. The prefix is little-endian
u32 and counts bytes of the body. A reader that reaches end-of-file mid-body treats the frame as
torn and drops the connection instead of waiting for the rest.
