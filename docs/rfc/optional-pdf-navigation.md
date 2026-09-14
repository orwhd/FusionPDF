# RFC: Optional `.pdf` Navigation Redirection

Status: draft, not approved for release.

## Scope

This experiment may only target HTTP/HTTPS main-frame navigations whose URL
path explicitly ends in `.pdf`. The extension must remain opt-in and must not
become the default PDF handler.

Known unsupported cases:

- PDF responses without a `.pdf` path suffix.
- `file://` PDFs.
- `blob:` and `data:` URLs.
- Navigation inside Chrome's built-in PDF viewer.
- Downloads whose final URL or content type is only known after the response.

## Permission Model

No broad host permission may be added to the stable manifest.

An experimental branch may use `optional_host_permissions`. Access must be
requested only after an explicit user action from settings, and the feature
must remain disabled when permission is absent or denied.

Suggested pre-permission copy:

> Allow FusionPDF to detect web addresses ending in `.pdf` and open them in
> its reader? Chrome will continue handling all other PDFs and local files.
> You can turn this off at any time.

Chrome may still display its own permission warning. If the requested origins
use wildcards, users may see a broad "read and change all your data" warning.
The actual permission surface and store-review impact must be approved before
this experiment can enter a release branch.

## Failure And Fallback

- Permission denied or revoked: leave navigation untouched.
- Extension reader fails to load: keep or restore the original URL in Chrome.
- Data fetch fails or is not a readable PDF: show an error and offer "Open in
  Chrome".
- URL does not explicitly end in `.pdf`: do not intercept.
- Redirects or response-type-only PDFs: do not attempt interception.

The extension must never create a redirect loop or replace Chrome with a blank
page when the reader cannot complete the flow.

## Disable, Revoke, And Uninstall

- Turning the setting off calls `chrome.permissions.remove()` for the optional
  origins and clears the feature preference.
- If Chrome removes the permission outside the extension, the setting must
  return to off and not prompt automatically.
- Uninstalling the extension removes its extension storage and optional
  permission grants according to Chrome behavior.

## Chrome Web Store Risk

- Broad optional host patterns may still trigger warnings and review scrutiny.
- URL-suffix matching can miss common PDF URLs and can match non-PDF content.
- Redirecting browser-owned navigation can be viewed as interfering with user
  expectations if the opt-in copy and off switch are not explicit.
- The feature is not eligible for the stable release until product and
  permission review are complete.

## Recommendation

Keep the current explicit entry points: drag and drop, file picker, toolbar
action, and the toolbar action context menu. Do not implement automatic
navigation in the stable release.
