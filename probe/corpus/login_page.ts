export function SignInButton() {
  return html`<button class="signin" onclick="${startFlow}">
    Continue with your provider
  </button>`;
}
async function startFlow() {
  const { url } = await fetch('/api/begin').then(r => r.json());
  location.assign(url);
}
