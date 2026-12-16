document.querySelector("#launch").onclick = async () => {
  try {
    const [tab] = await chrome.tabs.query({
      active: true,
      currentWindow: true,
    });
    if (!tab || !/^https?:/.test(tab.url || ""))
      throw Error("Open a regular website tab first.");
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["page.js"],
    });
    window.close();
  } catch (error) {
    document.querySelector("#status").textContent =
      "Could not open ARGUS. " + error.message;
  }
};
