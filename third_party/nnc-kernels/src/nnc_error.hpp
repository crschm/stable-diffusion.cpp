// Error state of the extract for the calling thread (see nnc_error.cpp).
#ifndef NNCK_ERROR_HPP
#define NNCK_ERROR_HPP

void nnck_error_clear();
bool nnck_error_failed();
const char* nnck_error_message();

#endif
