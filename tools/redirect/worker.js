// qumosdk.com sends every request, with its path and query, to the same place on qumostack.com.
export default {
  fetch(request) {
    const url = new URL(request.url);
    return Response.redirect(`https://qumostack.com${url.pathname}${url.search}`, 301);
  },
};
