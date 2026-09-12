export function createSingleFlight() {
  const activeRequests = new Map();

  return {
    run(key, task) {
      if (activeRequests.has(key)) {
        return activeRequests.get(key);
      }

      const request = Promise.resolve()
        .then(task)
        .finally(() => {
          activeRequests.delete(key);
        });

      activeRequests.set(key, request);
      return request;
    },

    has(key) {
      return activeRequests.has(key);
    },
  };
}
