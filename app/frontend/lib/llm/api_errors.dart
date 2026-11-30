import 'package:dio/dio.dart';

String dioDetail(DioException e) {
  final data = e.response?.data;
  if (data is Map && data['detail'] != null) return '${data['detail']}';
  return e.message ?? 'Request failed';
}
