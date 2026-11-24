A retried write carries the same request identifier as the first attempt, and the server
returns the stored outcome instead of applying it twice. Without that, a timeout is
indistinguishable from a failure and the caller cannot know whether to retry.
