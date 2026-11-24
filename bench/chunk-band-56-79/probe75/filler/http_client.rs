// The client keeps one connection per host and reuses it. A fresh connection per call
// costs a handshake, and the handshake is what a slow network punishes first.
