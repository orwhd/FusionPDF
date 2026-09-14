const readerUrl = chrome.runtime.getURL("reader.html");
const contextMenuId = "open-fusionpdf";

function openReader() {
  chrome.tabs.create({ url: readerUrl });
}

chrome.action.onClicked.addListener(openReader);

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: contextMenuId,
      title: "Open FusionPDF",
      contexts: ["action"],
    });
  });
});

chrome.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId === contextMenuId) {
    openReader();
  }
});
