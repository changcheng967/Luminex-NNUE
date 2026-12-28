// Stands in for curl's header where feed.cpp fetches nothing and curl is not installed: every request fails
#pragma once
#include <cstddef>

typedef void CURL;
typedef long long curl_off_t;
enum CURLcode { CURLE_OK = 0, CURLE_FAILED_INIT = 2, CURLE_WRITE_ERROR = 23 };
enum { CURL_GLOBAL_DEFAULT = 3, CURL_HTTP_VERSION_1_1 = 2 };
enum CURLoption {
    CURLOPT_XFERINFOFUNCTION, CURLOPT_XFERINFODATA, CURLOPT_WRITEFUNCTION, CURLOPT_WRITEDATA, CURLOPT_USERAGENT, CURLOPT_URL, CURLOPT_TCP_KEEPALIVE, CURLOPT_RANGE, CURLOPT_NOSIGNAL,
    CURLOPT_NOPROGRESS, CURLOPT_MAXREDIRS, CURLOPT_LOW_SPEED_TIME, CURLOPT_LOW_SPEED_LIMIT, CURLOPT_HTTP_VERSION, CURLOPT_HEADERFUNCTION, CURLOPT_HEADERDATA, CURLOPT_FOLLOWLOCATION,
    CURLOPT_CONNECTTIMEOUT, CURLOPT_BUFFERSIZE
};
inline CURLcode curl_global_init(long) { return CURLE_OK; }
inline CURL* curl_easy_init() { return nullptr; }
inline void curl_easy_cleanup(CURL*) {}
inline CURLcode curl_easy_perform(CURL*) { return CURLE_FAILED_INIT; }
inline const char* curl_easy_strerror(CURLcode) { return "this build fetches nothing"; }
template <class T> CURLcode curl_easy_setopt(CURL*, CURLoption, T) { return CURLE_OK; }
