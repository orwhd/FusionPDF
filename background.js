const readerUrl = chrome.runtime.getURL("reader.html");

chrome.action.onClicked.addListener(() => {
  chrome.tabs.create({ url: readerUrl });
});
